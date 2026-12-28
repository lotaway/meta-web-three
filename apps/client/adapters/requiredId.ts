export type WithRequiredId<T extends { id?: number | null }> = T & { id: number }

export function withRequiredId<T extends { id?: number | null }>(item: T): WithRequiredId<T> | null {
  const id = item.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return { ...item, id }
}

export function withRequiredIds<T extends { id?: number | null }>(
  items: readonly T[] | null | undefined
): WithRequiredId<T>[] {
  return (items ?? [])
    .map(withRequiredId)
    .filter((item): item is WithRequiredId<T> => item !== null)
}
