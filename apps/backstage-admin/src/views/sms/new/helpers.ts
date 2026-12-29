import type { PmsProduct } from '@/types/product'

export const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

export const buildSelectedProducts = (products: PmsProduct[]) => products.flatMap(product =>
  isValidId(product.id) ? [{ productId: product.id, productName: product.name }] : []
)
