import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { Check, RefreshCw, X } from 'lucide-react'
import { useMemo, useState } from 'react'
import { toast } from 'sonner'

import { Bar, Button, InlineError, PageTitle, Panel, Pill } from '../components/ui'
import { api, ApiError } from '../lib/api'
import { percent, plural, when } from '../lib/format'
import { useDishes } from '../lib/queries'
import type { AdminTrainingSample, RetrainJob, SampleStatus as Status, TrainingOverview } from '../lib/types'
import { SampleStatus } from './TeachPage'

const PAGE = 24
const WORKER_COMMAND = 'docker compose --profile retrain up -d retrainer'

function useOverview() {
  return useQuery({
    queryKey: ['admin', 'training', 'overview'],
    queryFn: api.admin.training.overview,
    // While a retrain is queued or running, keep checking on it.
    refetchInterval: (query) => (query.state.data?.active_job ? 4000 : 30000),
  })
}

function Counts({ data }: { data?: TrainingOverview }) {
  const cells = [
    { label: 'Waiting for review', value: data?.counts.pending },
    { label: 'Approved', value: data?.counts.approved },
    { label: 'In the current model', value: data?.counts.in_model },
    { label: 'Not used', value: data?.counts.rejected },
  ]
  return (
    <dl className="grid grid-cols-2 overflow-hidden bg-raised lg:grid-cols-4">
      {cells.map((cell, i) => (
        <div
          key={cell.label}
          className={clsx(
            'border-border px-5 py-4',
            i % 2 === 1 && 'border-l',
            i >= 2 && 'border-t lg:border-t-0',
            i === 2 && 'lg:border-l',
          )}
        >
          <dt className="text-[13px] text-muted">{cell.label}</dt>
          <dd className="num mt-1 text-[24px] leading-tight">
            {cell.value === undefined ? <Bar className="mt-1 h-6 w-10" /> : cell.value.toLocaleString('en-GB')}
          </dd>
        </div>
      ))}
    </dl>
  )
}

function jobLabel(job: RetrainJob) {
  if (job.status === 'queued') return <Pill tone="warning">Queued</Pill>
  if (job.status === 'running') return <Pill tone="warning">Training</Pill>
  if (job.status === 'failed') return <Pill tone="negative">Failed</Pill>
  return job.promoted ? <Pill tone="positive">New model in use</Pill> : <Pill>Kept the current model</Pill>
}

const change = (before: number | null, after: number | null) =>
  before === null || after === null ? '—' : `${percent(before, 1)} → ${percent(after, 1)}`

function RetrainPanel({ data, isError, refetch }: { data?: TrainingOverview; isError: boolean; refetch: () => void }) {
  const queryClient = useQueryClient()
  const retrain = useMutation({
    mutationFn: api.admin.training.retrain,
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['admin', 'training'] })
      toast.success('Retraining queued.')
    },
    onError: (error) => toast.error(error instanceof ApiError ? error.message : 'Could not start retraining.'),
  })

  const active = data?.active_job
  const approved = data?.counts.approved ?? 0
  let blocker: string | null = null
  if (active) blocker = 'A retrain is already under way.'
  else if (data && approved === 0) blocker = 'Approve at least one photo first.'

  return (
    <Panel title="Retrain the model">
      {isError ? (
        <InlineError message="Couldn’t load the training status." onRetry={refetch} />
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-[14px]">
            <span>
              <span className="text-muted">Model in use: </span>
              {data ? <span className="font-medium">{data.model ?? 'model service unreachable'}</span> : <Bar className="inline-block h-3.5 w-32 align-middle" />}
            </span>
            <span className="flex items-center gap-2">
              <span className={clsx('size-2', data?.worker_online ? 'bg-positive' : 'bg-negative')} aria-hidden="true" />
              <span className="text-muted">Retraining worker:</span>
              <span className="font-medium">{data ? (data.worker_online ? 'running' : 'not running') : '…'}</span>
            </span>
          </div>

          <p className="mt-4 max-w-2xl text-[14px] text-muted">
            Retraining fine-tunes the original model on its training photos plus every approved photo ({approved} now),
            then scores the old and new models on the same test photos. The app switches to the new model only if it is at
            least as good on both accuracy and macro-F1. It takes a few minutes on the GPU.
          </p>

          {data && !data.worker_online && (
            <p className="mt-3 border border-[var(--pill-warning-border)] bg-[var(--pill-warning-bg)] px-3.5 py-2.5 text-[13px] text-[var(--pill-warning-ink)]">
              The worker isn’t running, so a retrain will wait in the queue. Start it from the project folder:{' '}
              <code className="font-mono text-[12px]">{WORKER_COMMAND}</code>
            </p>
          )}

          {active && (
            <div className="mt-4 bg-sheet px-4 py-3 text-[14px]">
              <div className="flex flex-wrap items-center gap-3">
                {jobLabel(active)}
                <span className="text-muted">
                  {active.started_at ? `Started ${when(active.started_at)}` : `Queued ${when(active.created_at)}`} with{' '}
                  {plural(active.samples, 'photo')}
                </span>
              </div>
              {active.message && <p className="mt-2 text-[13px] text-muted">{active.message}</p>}
            </div>
          )}

          <div className="mt-5 flex flex-wrap items-center gap-3">
            <Button variant="primary" onClick={() => retrain.mutate()} busy={retrain.isPending} disabled={!data || !!blocker}>
              <RefreshCw className="size-4" aria-hidden="true" /> Retrain now
            </Button>
            {blocker && <span className="text-[13px] text-muted">{blocker}</span>}
          </div>
        </>
      )}
    </Panel>
  )
}

function History({ jobs }: { jobs: RetrainJob[] }) {
  if (jobs.length === 0) return null
  return (
    <section className="mt-6">
      <h2 className="mb-3 text-[15px] font-semibold text-ink">Retraining history</h2>
      <div className="overflow-x-auto bg-raised">
        <table className="w-full min-w-[760px] text-left text-[14px]">
          <thead className="text-[12px] text-muted">
            <tr>
              <th scope="col" className="h-10 px-5 font-normal">Requested</th>
              <th scope="col" className="h-10 px-5 font-normal">Result</th>
              <th scope="col" className="h-10 px-5 text-right font-normal">Photos</th>
              <th scope="col" className="h-10 px-5 text-right font-normal">Test accuracy</th>
              <th scope="col" className="h-10 px-5 text-right font-normal">Macro-F1</th>
            </tr>
          </thead>
          <tbody>
            {jobs.map((job) => (
              <tr key={job.id} className="border-t border-border align-top">
                <td className="px-5 py-3 whitespace-nowrap">{when(job.created_at)}</td>
                <td className="px-5 py-3">
                  <div className="flex flex-wrap items-center gap-2">
                    {jobLabel(job)}
                    {job.promoted && job.model_name && <span className="font-mono text-[12px] text-muted">{job.model_name}</span>}
                  </div>
                  {job.message && job.status !== 'running' && <p className="mt-1 max-w-md text-[12px] text-muted">{job.message}</p>}
                </td>
                <td className="num px-5 py-3 text-right">
                  {job.samples}
                  {job.skipped > 0 && <span className="block text-[12px] text-muted">{job.skipped} skipped</span>}
                </td>
                <td className="num px-5 py-3 text-right whitespace-nowrap">{change(job.current_accuracy, job.new_accuracy)}</td>
                <td className="num px-5 py-3 text-right whitespace-nowrap">{change(job.current_macro_f1, job.new_macro_f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-[12px] text-muted">
        Old model → retrained model, both on the same test photos. Skipped photos were copies of test photos, so they
        can’t be used for training without making the test score dishonest.
      </p>
    </section>
  )
}

const TABS: { status: Status; label: string }[] = [
  { status: 'pending', label: 'Waiting for review' },
  { status: 'approved', label: 'Approved' },
  { status: 'rejected', label: 'Not used' },
]

function ReviewCard({ sample }: { sample: AdminTrainingSample }) {
  const queryClient = useQueryClient()
  const { data: dishes = [] } = useDishes()
  const [label, setLabel] = useState(sample.label)
  const review = useMutation({
    mutationFn: (status: Status) => api.admin.training.review(sample.id, { status, label }),
    onSuccess: (_, status) => {
      queryClient.invalidateQueries({ queryKey: ['admin', 'training'] })
      toast.success(status === 'approved' ? 'Approved for training.' : status === 'rejected' ? 'Marked as not used.' : 'Sent back for review.')
    },
    onError: (error) => toast.error(error instanceof ApiError ? error.message : 'Could not save that.'),
  })
  const relabelled = label !== sample.label

  return (
    <li className="flex flex-col bg-raised p-2">
      <a href={sample.image_url} target="_blank" rel="noreferrer" className="block" title="Open the full photo">
        <img src={sample.thumb_url} alt={`Photo labelled ${sample.label_name}`} className="aspect-square w-full object-cover" />
      </a>
      <div className="mt-2 min-w-0 leading-tight">
        <p className="truncate text-[13px] font-medium text-ink">{sample.user.name}</p>
        <p className="truncate text-[12px] text-muted">
          {sample.source === 'scan' ? 'Answer to a scan' : 'Uploaded'} · {when(sample.created_at)}
        </p>
      </div>
      <label className="mt-2 block text-[12px] text-muted" htmlFor={`label-${sample.id}`}>
        Dish {relabelled && <span className="text-ink">(changed from {sample.label_name})</span>}
      </label>
      <select
        id={`label-${sample.id}`}
        value={label}
        onChange={(event) => setLabel(event.target.value)}
        className="mt-1 h-9 w-full border border-control bg-surface px-2 text-[14px] text-ink"
      >
        {dishes.map((dish) => (
          <option key={dish.slug} value={dish.slug}>
            {dish.name}
          </option>
        ))}
      </select>
      <div className="mt-2">
        <SampleStatus sample={sample} />
      </div>
      <div className="mt-auto flex flex-col gap-2 pt-3">
        {(sample.status !== 'approved' || relabelled) && (
          <Button size="sm" variant="primary" busy={review.isPending && review.variables === 'approved'} disabled={review.isPending} onClick={() => review.mutate('approved')}>
            <Check className="size-4" aria-hidden="true" /> Approve
          </Button>
        )}
        {sample.status !== 'rejected' && (
          <Button size="sm" variant="secondary" busy={review.isPending && review.variables === 'rejected'} disabled={review.isPending} onClick={() => review.mutate('rejected')}>
            <X className="size-4" aria-hidden="true" /> Don’t use
          </Button>
        )}
      </div>
    </li>
  )
}

function ReviewQueue({ counts }: { counts?: TrainingOverview['counts'] }) {
  const [status, setStatus] = useState<Status>('pending')
  const query = useInfiniteQuery({
    queryKey: ['admin', 'training', 'samples', status],
    queryFn: ({ pageParam }) => api.admin.training.samples({ status, limit: PAGE, offset: pageParam }),
    initialPageParam: 0,
    getNextPageParam: (last, pages) => {
      const loaded = pages.reduce((n, p) => n + p.items.length, 0)
      return loaded < last.total ? loaded : undefined
    },
  })
  const items = useMemo(() => query.data?.pages.flatMap((p) => p.items) ?? [], [query.data])
  const tally = { pending: counts?.pending, approved: counts?.approved, rejected: counts?.rejected }

  return (
    <section className="mt-10">
      <h2 className="text-[15px] font-semibold text-ink">Labelled photos</h2>
      <p className="mt-1 mb-4 text-[13px] text-muted">
        Check that each photo shows one dish and that the label is right. Fix the dish if it’s wrong, then approve.
      </p>
      <div role="tablist" aria-label="Filter photos" className="mb-4 flex flex-wrap gap-2">
        {TABS.map((tab) => (
          <button
            key={tab.status}
            type="button"
            role="tab"
            aria-selected={status === tab.status}
            onClick={() => setStatus(tab.status)}
            className={clsx(
              'h-9 border px-3.5 text-[14px] transition-colors duration-150',
              status === tab.status ? 'border-ink bg-ink text-sheet' : 'border-control bg-surface text-ink hover:bg-raised',
            )}
          >
            {tab.label}
            {tally[tab.status] !== undefined && <span className="num ml-1.5 opacity-70">{tally[tab.status]}</span>}
          </button>
        ))}
      </div>

      {query.isLoading ? (
        <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          {[0, 1, 2, 3].map((i) => (
            <li key={i} className="bg-raised p-2">
              <Bar className="aspect-square w-full" />
              <Bar className="mt-2 h-3.5 w-24" />
            </li>
          ))}
        </ul>
      ) : query.isError ? (
        <InlineError message="Couldn’t load the photos." onRetry={() => query.refetch()} />
      ) : items.length === 0 ? (
        <p className="border border-dashed border-control px-4 py-4 text-[14px] text-muted">
          {status === 'pending' ? 'Nothing waiting for review.' : status === 'approved' ? 'No approved photos yet.' : 'No photos marked as not used.'}
        </p>
      ) : (
        <>
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            {items.map((sample) => (
              <ReviewCard key={`${sample.id}-${sample.status}-${sample.label}`} sample={sample} />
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

export default function AdminTrainingPage() {
  const { data, isError, refetch } = useOverview()
  return (
    <>
      <PageTitle title="Training" sub="Photos people have labelled, and retraining the model with the ones you approve." />
      <Counts data={data} />
      <div className="mt-4">
        <RetrainPanel data={data} isError={isError} refetch={() => refetch()} />
      </div>
      <History jobs={data?.jobs ?? []} />
      <ReviewQueue counts={data?.counts} />
    </>
  )
}
