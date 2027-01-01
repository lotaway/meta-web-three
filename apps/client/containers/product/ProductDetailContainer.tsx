import React, { useEffect, useState, type ReactNode } from 'react';
import { toProductDetailVM, type ProductDetailVM } from '@/adapters/productAdapter';
import { productApi } from '@/api/generated';

export interface ProductDetailContainerState {
  productDetails: ProductDetailVM | null;
  isPageLoading: boolean;
  loadError: 'not-found' | 'load-failed' | null;
}

interface ProductDetailContainerProps {
  productId: number | null;
  children: (state: ProductDetailContainerState) => ReactNode;
}

type LoadResult = Pick<ProductDetailContainerState, 'productDetails' | 'loadError'>

function isValidProductId(productId: number | null): productId is number {
  return productId !== null && Number.isSafeInteger(productId) && productId > 0
}

async function fetchProductDetail(productId: number | null): Promise<LoadResult> {
  if (!isValidProductId(productId)) return { productDetails: null, loadError: 'not-found' }
  try {
    const response = await productApi.getProduct({ id: productId });
    return { productDetails: response.data ? toProductDetailVM(response.data) : null, loadError: response.data ? null : 'not-found' }
  } catch (error: unknown) {
    console.error('Failed to load product detail:', error)
    return { productDetails: null, loadError: 'load-failed' }
  }
}

export function ProductDetailContainer({ productId, children }: ProductDetailContainerProps) {
  const [productDetails, setProductDetails] = useState<ProductDetailVM | null>(null);
  const [isPageLoading, setIsPageLoading] = useState(true);
  const [loadError, setLoadError] = useState<'not-found' | 'load-failed' | null>(null);
  useEffect(() => {
    let mounted = true;
    setIsPageLoading(true);
    setProductDetails(null);
    setLoadError(null);
    void fetchProductDetail(productId).then(result => {
      if (!mounted) return
      setProductDetails(result.productDetails)
      setLoadError(result.loadError)
      setIsPageLoading(false)
    })
    return () => { mounted = false };
  }, [productId]);
  return <>{children({ productDetails, isPageLoading, loadError })}</>;
}
