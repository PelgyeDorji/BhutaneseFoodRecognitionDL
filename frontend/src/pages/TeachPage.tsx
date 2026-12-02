import { useInfiniteQuery, useMutation, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { ImageUp, RotateCcw, Trash2 } from 'lucide-react'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { toast } from 'sonner'

import { DishPicker } from '../components/DishPicker'
import { Bar, Button, InlineError, PageTitle, Panel, Pill } from '../components/ui'
import { api, ApiError } from '../lib/api'
import { plural, when } from '../lib/format'
import { ACCEPT_ATTR, MAX_UPLOAD_MB, PhotoProblem, preparePhoto } from '../lib/image'
import { useDishes } from '../lib/queries'
import type { TrainingSample } from '../lib/types'

const PAGE = 24

export function SampleStatus({ sample }: { sample: TrainingSample }) {
  if (sample.status === 'pending') return <Pill tone="warning">Waiting for review</Pill>
  if (sample.status === 'rejected') return <Pill>Not used</Pill>
  if (sample.in_model) return <Pill tone="positive">In the model</Pill>
  return <Pill tone="positive">Approved</Pill>
}

const STEPS = [
  ['You label a photo', 'Here, or by answering “Is it right?” after a scan.'],
  ['An admin checks it', 'Only photos an admin approves are used, so a wrong label can’t teach the model a mistake.'],
  ['The model is retrained', 'It learns from every approved photo. The new version replaces the current one only if it scores at least as well on a fixed set of test photos.'],
] as const

function HowItLearns() {
  return (
    <Panel title="How the model learns" className="h-full">
      <ol className="space-y-4">
        {STEPS.map(([title, text], i) => (
          <li key={title} className="flex gap-3">
            <span className="num grid size-7 flex-none place-items-center bg-accent-soft text-[13px] font-semibold text-accent-ink">
              {i + 1}
            </span>
            <span className="min-w-0">
              <span className="block text-[14px] font-medium text-ink">{title}</span>
              <span className="mt-0.5 block text-[13px] text-muted">{text}</span>
            </span>
          </li>
        ))}
      </ol>
    </Panel>
  )
}

function AddPhoto() {
  const queryClient = useQueryClient()
  const { data: dishes = [] } = useDishes()
  const input = useRef<HTMLInputElement>(null)
  const [photo, setPhoto] = useState<{ blob: Blob; url: string } | null>(null)
  const [dish, setDish] = useState<string | null>(null)
  const [problem, setProblem] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)

  const url = photo?.url
  useEffect(() => () => void (url && URL.revokeObjectURL(url)), [url])

  const choose = useCallback(async (file: Blob) => {
    setProblem(null)
    try {
      const blob = await preparePhoto(file)
      setPhoto({ blob, url: URL.createObjectURL(blob) })
    } catch (error) {
      setProblem(error instanceof PhotoProblem ? error.message : 'That photo couldn’t be used.')
    }
  }, [])

  const send = useMutation({
    mutationFn: () => api.training.contribute(photo!.blob, dish!),
    onSuccess: () => {
      setPhoto(null)
      setDish(null)
      queryClient.invalidateQueries({ queryKey: ['training', 'mine'] })
      toast.success('Thanks. Your photo is waiting for an admin to check it.')
    },
    onError: (error) => {
      const message = error instanceof ApiError ? error.message : 'Could not send that photo.'
      setProblem(message)
      toast.error(message)
    },
  })

  return (
    <Panel title="Add a photo" className="h-full">
      <input
        ref={input}
        type="file"
        accept={ACCEPT_ATTR}
        className="sr-only"
        tabIndex={-1}
        onChange={(event) => {
          const file = event.target.files?.[0]
          if (file) choose(file)
          event.target.value = ''
        }}
      />
      <div className="grid gap-6 md:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        {photo ? (
          <div>
            <img src={photo.url} alt="The photo you chose" className="aspect-[4/3] w-full object-cover" />
            <Button variant="ghost" size="sm" className="mt-3 -ml-2" onClick={() => input.current?.click()}>
              <RotateCcw className="size-4" aria-hidden="true" /> Choose another photo
            </Button>
          </div>
        ) : (
          <div
            onDragOver={(event) => {
              event.preventDefault()
              setDragging(true)
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(event) => {
              event.preventDefault()
              setDragging(false)
              const file = event.dataTransfer.files[0]
              if (file) choose(file)
            }}
            className={clsx(
              'grid aspect-[4/3] place-items-center border border-dashed px-6 text-center transition-colors duration-150',
              dragging ? 'border-primary bg-accent-soft/50' : 'border-control bg-sheet',
            )}
          >
            <div>
              <p className="font-serif text-[18px] font-semibold leading-snug">Drop a photo here</p>
              <p className="mt-1 text-[13px] text-muted">JPEG, PNG or WebP, up to {MAX_UPLOAD_MB} MB</p>
              <Button variant="secondary" size="sm" className="mt-4" onClick={() => input.current?.click()}>
                <ImageUp className="size-4" aria-hidden="true" /> Choose a photo
              </Button>
            </div>
          </div>
        )}

        <div className="min-w-0">
          <DishPicker dishes={dishes} value={dish} onChange={setDish} legend="Which dish is it?" />
          <p className="mt-5 text-[13px] text-muted">
            One dish per photo, as close as you can. An admin sees the photo and your name while checking it, and
            approved photos are used to train the model.
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <Button variant="primary" onClick={() => send.mutate()} busy={send.isPending} disabled={!photo || !dish}>
              Send for review
            </Button>
            {!photo && <span className="text-[13px] text-muted">Choose a photo first.</span>}
            {photo && !dish && <span className="text-[13px] text-muted">Pick the dish.</span>}
          </div>
          {problem && (
            <div className="mt-3">
              <InlineError message={problem} />
            </div>
          )}
        </div>
      </div>
    </Panel>
  )
}

function MyPhotos() {
  const queryClient = useQueryClient()
  const query = useInfiniteQuery({
    queryKey: ['training', 'mine'],
    queryFn: ({ pageParam }) => api.training.mine({ limit: PAGE, offset: pageParam }),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => {
      const loaded = pages.reduce((n, p) => n + p.items.length, 0)
      return loaded < last.total ? loaded : undefined
    },
  })
  const items = useMemo(() => query.data?.pages.flatMap((p) => p.items) ?? [], [query.data])
  const total = query.data?.pages[0]?.total ?? 0

  const withdraw = useMutation({
    mutationFn: (id: number) => api.training.remove(id),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['training', 'mine'] })
      toast.success('Removed. It won’t be used for training.')
    },
    onError: (error) => toast.error(error instanceof ApiError ? error.message : 'Could not remove that photo.'),
  })

  return (
    <section className="mt-10">
      <h2 className="mb-1 text-[15px] font-semibold text-ink">Your labelled photos</h2>
      <p className="mb-4 text-[13px] text-muted">
        {total ? `${plural(total, 'photo')}, from this page and from your answers to scans.` : 'Photos you label appear here.'}
      </p>
      {query.isLoading ? (
        <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          {[0, 1, 2, 3].map((i) => (
            <li key={i} className="bg-raised p-2">
              <Bar className="aspect-square w-full" />
              <Bar className="mt-2 h-3.5 w-20" />
            </li>
          ))}
        </ul>
      ) : query.isError ? (
        <InlineError message="Couldn’t load your photos." onRetry={() => query.refetch()} />
      ) : items.length === 0 ? (
        <p className="border border-dashed border-control px-4 py-4 text-[14px] text-muted">
          Nothing yet. Add a photo above, or answer “Is it right?” after your next scan.
        </p>
      ) : (
        <>
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {items.map((sample) => (
              <li key={sample.id} className="bg-raised p-2">
                <img src={sample.thumb_url} alt={`Your photo labelled ${sample.label_name}`} className="aspect-square w-full object-cover" />
                <div className="mt-2 flex items-start justify-between gap-2">
                  <div className="min-w-0 leading-tight">
                    <p className="truncate font-serif text-[15px] font-semibold">{sample.label_name}</p>
                    <p className="truncate text-[12px] text-muted">
                      {sample.source === 'scan' ? 'From a scan' : 'Uploaded'} · {when(sample.created_at)}
                    </p>
                  </div>
                  <button
                    type="button"
                    className="grid size-8 flex-none place-items-center text-muted transition-colors hover:bg-active hover:text-negative"
                    aria-label={`Remove the ${sample.label_name} photo from training`}
                    title="Remove from training"
                    disabled={withdraw.isPending}
                    onClick={() => withdraw.mutate(sample.id)}
                  >
                    <Trash2 className="size-4" aria-hidden="true" />
                  </button>
                </div>
                <div className="mt-2">
                  <SampleStatus sample={sample} />
                </div>
              </li>
            ))}
          </ul>
          {query.hasNextPage && (
            <Button size="sm" className="mt-5" busy={query.isFetchingNextPage} onClick={() => query.fetchNextPage()}>
              Load more
            </Button>
          )}
        </>
      )}
    </section>
  )
}

export default function TeachPage() {
  return (
    <>
      <PageTitle
        title="Teach the model"
        sub="Add a photo of a dish and say what it is. Approved photos teach the model at its next retraining."
      />
      <div className="grid gap-4 lg:grid-cols-[minmax(0,8fr)_minmax(0,4fr)]">
        <AddPhoto />
        <HowItLearns />
      </div>
      <MyPhotos />
    </>
  )
}
