import clsx from 'clsx'

import type { Dish } from '../lib/types'

/** One-tap dish choice, as toggle buttons. */
export function DishPicker({
  dishes,
  value,
  onChange,
  legend,
}: {
  dishes: Dish[]
  value: string | null
  onChange: (slug: string) => void
  legend: string
}) {
  return (
    <fieldset>
      <legend className="mb-3 text-[14px] font-medium text-ink">{legend}</legend>
      <div className="flex flex-wrap gap-2">
        {dishes.map((dish) => (
          <button
            key={dish.slug}
            type="button"
            onClick={() => onChange(dish.slug)}
            aria-pressed={value === dish.slug}
            className={clsx(
              'h-9 border px-3.5 text-[14px] transition-[background-color,border-color,transform] duration-150 active:scale-[0.97]',
              value === dish.slug ? 'border-ink bg-ink text-sheet' : 'border-control bg-surface text-ink hover:bg-raised',
            )}
          >
            {dish.name}
          </button>
        ))}
      </div>
    </fieldset>
  )
}
