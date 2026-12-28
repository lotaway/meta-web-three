import React, { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { categoryApi } from '@/api/generated';
import type { ProductCategory } from '@/src/generated/api/models/ProductCategory';

export interface CategoryVM {
  id: number;
  name: string;
  icon?: string;
  parentId: number;
}

export interface CategoryContainerState {
  primaryCategories: CategoryVM[];
  secondaryCategories: CategoryVM[];
  selectedMainCategoryId: number | null;
  onMainCategorySelect: (categoryId: number) => void;
}

interface CategoryContainerProps {
  rootCategoryId?: number;
  children: (state: CategoryContainerState) => ReactNode;
}

function toCategoryVM(pc: ProductCategory): CategoryVM | null {
  const id = pc.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    name: pc.name ?? '',
    icon: pc.icon ?? undefined,
    parentId: pc.parentId ?? 0,
  };
}

export function CategoryContainer({ rootCategoryId = 0, children }: CategoryContainerProps) {
  const [primaryCategories, setPrimaryCategories] = useState<CategoryVM[]>([]);
  const [secondaryCategories, setSecondaryCategories] = useState<CategoryVM[]>([]);
  const [selectedMainCategoryId, setSelectedMainCategoryId] = useState<number | null>(null);
  const requestIdRef = useRef(0)

  const fetchChildren = useCallback(async (parentId: number) => {
    const response = await categoryApi.viewChildren({ parentId });
    return (response.data ?? []).map(toCategoryVM).filter((item): item is CategoryVM => item !== null);
  }, [])

  const onMainCategorySelect = useCallback((categoryId: number) => {
    setSelectedMainCategoryId(categoryId);
    const requestId = ++requestIdRef.current
    void fetchChildren(categoryId)
      .then(categories => {
        if (requestId === requestIdRef.current) setSecondaryCategories(categories)
      })
      .catch(() => {
        if (requestId === requestIdRef.current) setSecondaryCategories([])
      });
  }, [fetchChildren]);

  useEffect(() => {
    const requestId = ++requestIdRef.current
    const init = async () => {
      try {
        const root = await fetchChildren(rootCategoryId)
        if (requestId !== requestIdRef.current) return
        setPrimaryCategories(root)
        if (root.length === 0) {
          setSelectedMainCategoryId(null)
          setSecondaryCategories([])
          return
        }
        const firstId = root[0].id
        setSelectedMainCategoryId(firstId)
        const second = await fetchChildren(firstId)
        if (requestId === requestIdRef.current) setSecondaryCategories(second)
      } catch {
        if (requestId !== requestIdRef.current) return
        setPrimaryCategories([])
        setSecondaryCategories([])
        setSelectedMainCategoryId(null)
      }
    }
    void init()
    return () => {
      requestIdRef.current += 1
    }
  }, [fetchChildren, rootCategoryId])

  return <>{children({ primaryCategories, secondaryCategories, selectedMainCategoryId, onMainCategorySelect })}</>;
}
