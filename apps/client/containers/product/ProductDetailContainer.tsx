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

export function ProductDetailContainer({ productId, children }: ProductDetailContainerProps) {
  const [productDetails, setProductDetails] = useState<ProductDetailVM | null>(null);
  const [isPageLoading, setIsPageLoading] = useState(true);
  const [loadError, setLoadError] = useState<'not-found' | 'load-failed' | null>(null);

  useEffect(() => {
    let mounted = true;

    const load = async () => {
      if (productId === null || !Number.isSafeInteger(productId) || productId <= 0) {
        if (mounted) {
          setProductDetails(null);
          setLoadError('not-found');
          setIsPageLoading(false);
        }
        return;
      }
      try {
        const response = await productApi.getProduct({ id: productId });
        if (mounted) {
          setProductDetails(response.data ? toProductDetailVM(response.data) : null);
          setLoadError(response.data ? null : 'not-found');
        }
      } catch (error: unknown) {
        if (mounted) {
          console.error('Failed to load product detail:', error);
          setProductDetails(null);
          setLoadError('load-failed');
        }
      } finally {
        if (mounted) {
          setIsPageLoading(false);
        }
      }
    };

    setIsPageLoading(true);
    setProductDetails(null);
    setLoadError(null);
    void load();

    return () => {
      mounted = false;
    };
  }, [productId]);

  return <>{children({ productDetails, isPageLoading, loadError })}</>;
}
