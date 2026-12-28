import { ProductDTO } from '@/src/generated/api/models/ProductDTO';
import { ProductDetailDTO } from '@/src/generated/api/models/ProductDetailDTO';

export interface ProductDetailVM {
  id: number;
  skuId: number;
  name: string;
  pic: string;
  albumPics: string;
  price: number;
  originalPrice: number;
  subTitle: string;
  description?: string;
  detailMobileHtml: string;
  brandName?: string;
  categoryName?: string;
  sale: number;
  stock: number;
}

export interface ProductListItemVM {
  id: number;
  name: string;
  pic: string;
  price: number;
  subTitle?: string;
}

export function toProductDetailVM(dto: ProductDetailDTO): ProductDetailVM | null {
  const id = dto.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    skuId: dto.goodsEntityId ?? 0,
    name: dto.goodsName ?? '',
    pic: dto.imageUrl ?? '',
    albumPics: (dto.pictures ?? []).join(','),
    price: dto.salePrice ?? 0,
    originalPrice: dto.marketPrice ?? 0,
    subTitle: dto.goodsRemark ?? '',
    detailMobileHtml: '',
    sale: parseInt(String(dto.saleCount ?? '0'), 10),
    stock: dto.inventory ?? 0,
  };
}

