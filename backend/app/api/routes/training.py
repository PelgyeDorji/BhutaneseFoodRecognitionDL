"""Learning from users: labelled photos (Teach page), admin review and retraining.

Users label photos; admins decide which ones the model may learn from and start retraining.
See app.services.training for the whole flow.
"""

import logging
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import selectinload
from starlette.concurrency import run_in_threadpool

from app.api.deps import AdminUser, CurrentUser, DbSession, require_admin
from app.api.routes.predictions import _dish_name, _read_capped
from app.core.config import get_settings
from app.models import RetrainJob, TrainingSample
from app.schemas import (
    AdminTrainingSampleOut,
    AdminTrainingSamplesOut,
    Owner,
    RetrainJobOut,
    ReviewIn,
    SampleStatus,
    TrainingCounts,
    TrainingOverviewOut,
    TrainingSampleOut,
    TrainingSamplesOut,
)
from app.services import training
from app.services.dishes import DISH_SLUGS
from app.services.images import ImageRejected, delete_image, load_upload, resolve_image, save_image, thumb_name
from app.services.predictor import get_predictor

log = logging.getLogger("app.training")
router = APIRouter(tags=["training"])
admin_router = APIRouter(prefix="/admin/training", tags=["admin"], dependencies=[Depends(require_admin)])


def to_out(sample: TrainingSample) -> TrainingSampleOut:
    return TrainingSampleOut(
        id=sample.id,
        label=sample.label,
        label_name=_dish_name(sample.label),
        source=sample.source,  # type: ignore[arg-type]
        status=sample.status,  # type: ignore[arg-type]
        in_model=sample.in_model,
        created_at=sample.created_at,
        image_url=f"/api/training/samples/{sample.id}/image",
        thumb_url=f"/api/training/samples/{sample.id}/image?size=thumb",
    )


def _owned(db: DbSession, user_id: int, sample_id: int) -> TrainingSample:
    sample = db.scalar(select(TrainingSample).where(TrainingSample.id == sample_id, TrainingSample.user_id == user_id))
    if sample is None:
        # 404 rather than 403 so ids belonging to others are not confirmed to exist.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Photo not found.")
    return sample


# --- Users --------------------------------------------------------------------------------------


@router.post("/training/samples", response_model=TrainingSampleOut, status_code=status.HTTP_201_CREATED)
async def contribute(
    user: CurrentUser,
    db: DbSession,
    file: Annotated[UploadFile, File()],
    label: Annotated[str, Form(max_length=64)],
) -> TrainingSampleOut:
    """Teach page: a photo and the dish it shows, queued for an admin's review."""
    if label not in DISH_SLUGS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Pick one of the supported dishes.")
    limit = get_settings().max_pending_samples
    if training.pending_count(db, user.id) >= limit:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            f"You already have {limit} photos waiting for review. Add more once some have been checked.",
        )
    data = await _read_capped(file, get_settings().max_upload_bytes)
    try:
        image = await run_in_threadpool(load_upload, data)
    except ImageRejected as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    image_path = await run_in_threadpool(save_image, image)
    sample = TrainingSample(user_id=user.id, image_path=image_path, label=label, source="upload")
    db.add(sample)
    db.commit()
    db.refresh(sample)
    return to_out(sample)


@router.get("/training/samples", response_model=TrainingSamplesOut)
def my_samples(
    user: CurrentUser,
    db: DbSession,
    limit: Annotated[int, Query(ge=1, le=100)] = 24,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TrainingSamplesOut:
    where = [TrainingSample.user_id == user.id]
    total = db.scalar(select(func.count()).select_from(TrainingSample).where(*where)) or 0
    rows = db.scalars(
        select(TrainingSample)
        .where(*where)
        .order_by(TrainingSample.created_at.desc(), TrainingSample.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return TrainingSamplesOut(items=[to_out(s) for s in rows], total=total)


@router.delete("/training/samples/{sample_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_sample(sample_id: int, user: CurrentUser, db: DbSession) -> None:
    """Withdraw a photo from training. A scan's own photo stays in the user's history."""
    sample = _owned(db, user.id, sample_id)
    image_path, uploaded = sample.image_path, sample.source == "upload"
    db.delete(sample)
    db.commit()
    if uploaded:
        delete_image(image_path)


@router.get("/training/samples/{sample_id}/image", include_in_schema=False)
def sample_image(
    sample_id: int, user: CurrentUser, db: DbSession, size: Literal["full", "thumb"] = "full"
) -> FileResponse:
    if user.is_admin:
        sample = db.get(TrainingSample, sample_id)
        if sample is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Photo not found.")
    else:
        sample = _owned(db, user.id, sample_id)
    path = resolve_image(thumb_name(sample.image_path)) if size == "thumb" else None
    path = path or resolve_image(sample.image_path)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


# --- Admins -------------------------------------------------------------------------------------


@admin_router.get("/samples", response_model=AdminTrainingSamplesOut)
def review_queue(
    db: DbSession,
    status_filter: Annotated[SampleStatus, Query(alias="status")] = "pending",
    limit: Annotated[int, Query(ge=1, le=100)] = 24,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> AdminTrainingSamplesOut:
    where = [TrainingSample.status == status_filter]
    total = db.scalar(select(func.count()).select_from(TrainingSample).where(*where)) or 0
    rows = db.scalars(
        select(TrainingSample)
        .where(*where)
        .options(selectinload(TrainingSample.user))
        .order_by(TrainingSample.created_at.desc(), TrainingSample.id.desc())
        .limit(limit)
        .offset(offset)
    ).all()
    return AdminTrainingSamplesOut(
        items=[
            AdminTrainingSampleOut(
                **to_out(s).model_dump(), user=Owner(id=s.user.id, name=s.user.name, email=s.user.email)
            )
            for s in rows
        ],
        total=total,
    )


@admin_router.patch("/samples/{sample_id}", response_model=TrainingSampleOut)
def review_sample(sample_id: int, body: ReviewIn, admin: AdminUser, db: DbSession) -> TrainingSampleOut:
    sample = db.get(TrainingSample, sample_id)
    if sample is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Photo not found.")
    training.review(db, sample, admin, body.status, body.label)
    return to_out(sample)


def _overview(db: DbSession) -> TrainingOverviewOut:
    active = training.active_job(db)
    if active is not None:
        training.sync_job(db, active)
        active = training.active_job(db)

    def count(*where) -> int:
        return db.scalar(select(func.count(TrainingSample.id)).where(*where)) or 0

    jobs = db.scalars(select(RetrainJob).order_by(RetrainJob.id.desc()).limit(10)).all()
    return TrainingOverviewOut(
        counts=TrainingCounts(
            pending=count(TrainingSample.status == "pending"),
            approved=count(TrainingSample.status == "approved"),
            rejected=count(TrainingSample.status == "rejected"),
            in_model=count(TrainingSample.in_model.is_(True)),
            approved_not_in_model=count(TrainingSample.status == "approved", TrainingSample.in_model.is_(False)),
        ),
        model=get_predictor().name,
        worker_online=training.worker_online(),
        active_job=RetrainJobOut.model_validate(active) if active else None,
        jobs=[RetrainJobOut.model_validate(j) for j in jobs],
    )


@admin_router.get("/overview", response_model=TrainingOverviewOut)
def overview(db: DbSession) -> TrainingOverviewOut:
    return _overview(db)


@admin_router.post("/retrain", response_model=RetrainJobOut, status_code=status.HTTP_202_ACCEPTED)
async def retrain(admin: AdminUser, db: DbSession) -> RetrainJobOut:
    try:
        job = await run_in_threadpool(training.create_job, db, admin)
    except training.RetrainRefused as exc:
        raise HTTPException(exc.status_code, str(exc)) from None
    return RetrainJobOut.model_validate(job)
