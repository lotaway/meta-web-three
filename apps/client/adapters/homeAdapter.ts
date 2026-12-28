import type { Brand } from '@/src/generated/api/models/Brand';
import type { ProductDTO } from '@/src/generated/api/models/ProductDTO';

export interface AdvertiseItem {
  id: number;
  pic: string;
  name: string;
  link?: string;
}

export interface BrandItem {
  id: number;
  name: string;
  logo: string;
  productCount: number;
}

export interface ProductItem {
  id: number;
  name: string;
  pic: string;
  price: number;
  subTitle?: string;
  originalPrice?: number;
}

export interface FlashProductItem {
  id: number;
  productId: number;
  name: string;
  pic: string;
  price: number;
  originalPrice?: number;
}

export interface FlashPromotion {
  productList: FlashProductItem[];
  startTime?: string;
  endTime?: string;
}

export interface MallHomeContent {
  advertiseList: AdvertiseItem[];
  brandList: BrandItem[];
  homeFlashPromotion: FlashPromotion | null;
  newProductList: ProductItem[];
  hotProductList: ProductItem[];
  recommendedProductList: ProductItem[];
  subjectList: unknown[];
}

export interface CategoryItem {
  id: number;
  name: string;
  parentId: number;
  children?: CategoryItem[];
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? value as Record<string, unknown>
    : null
}

function toFlashProductItem(value: unknown): FlashProductItem | null {
  const product = asRecord(value)
  if (!product) return null
  const productId = Number(product.productId)
  if (!Number.isSafeInteger(productId) || productId <= 0) return null
  const price = Number(product.flashPromotionPrice ?? 0)
  return {
    id: productId,
    productId,
    name: typeof product.productName === 'string' ? product.productName : '',
    pic: typeof product.productPic === 'string' ? product.productPic : '',
    price: Number.isFinite(price) ? price : 0,
  }
}

export function toFlashPromotion(value: unknown): FlashPromotion | null {
  if (!Array.isArray(value)) return null
  const promotion = asRecord(value[0])
  if (!promotion || !Array.isArray(promotion.sessions)) return null
  const sessions = promotion.sessions.map(asRecord).filter((session): session is Record<string, unknown> => session !== null)
  const productList = sessions.flatMap(session => Array.isArray(session.products) ? session.products.map(toFlashProductItem).filter((item): item is FlashProductItem => item !== null) : [])
  if (productList.length === 0) return null
  const firstSession = sessions[0]
  return {
    productList,
    startTime: typeof firstSession.startTime === 'string' ? firstSession.startTime : undefined,
    endTime: typeof firstSession.endTime === 'string' ? firstSession.endTime : undefined,
  }
}

export function toBrandItem(brand: Brand): BrandItem | null {
  const id = brand.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    name: brand.name ?? '',
    logo: brand.logo ?? '',
    productCount: brand.productCount ?? 0,
  };
}

export function toAdvertiseItem(input: unknown): AdvertiseItem | null {
  const advertise = asRecord(input)
  const id = Number(advertise?.id)
  if (!Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    name: typeof advertise?.name === 'string' ? advertise.name : '',
    pic: typeof advertise?.pic === 'string' ? advertise.pic : '',
    link: typeof advertise?.url === 'string' ? advertise.url : undefined,
  };
}

export function toProductItem(dto: ProductDTO): ProductItem | null {
  const id = dto.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    name: dto.name ?? '',
    pic: dto.imageUrl ?? '',
    price: parseFloat(dto.price ?? '0'),
    subTitle: undefined,
    originalPrice: undefined,
  };
}
