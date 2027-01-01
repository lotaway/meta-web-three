import React, { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { Alert } from 'react-native';
import { useTranslation } from 'react-i18next';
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

type Translate = ReturnType<typeof useTranslation>['t']

type CategorySetters = {
  setPrimaryCategories: (value: CategoryVM[]) => void;
  setSecondaryCategories: (value: CategoryVM[]) => void;
  setSelectedMainCategoryId: (value: number | null) => void;
}

function toCategoryVM(pc: ProductCategory): CategoryVM | null {
  const id = pc.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return { id, name: pc.name ?? '', icon: pc.icon ?? undefined, parentId: pc.parentId ?? 0 };
}

async function fetchChildren(parentId: number) {
  const response = await categoryApi.viewChildren({ parentId });
  return (response.data ?? []).map(toCategoryVM).filter((item): item is CategoryVM => item !== null);
}

async function selectMainCategory(categoryId: number, requestIdRef: { current: number }, setSecondaryCategories: (value: CategoryVM[]) => void, t: Translate) {
  const requestId = ++requestIdRef.current
  try {
    const categories = await fetchChildren(categoryId)
    if (requestId === requestIdRef.current) setSecondaryCategories(categories)
  } catch (error: unknown) {
    if (requestId !== requestIdRef.current) return
    console.error('Failed to load secondary categories:', error)
    setSecondaryCategories([])
    Alert.alert(t('common.error'), t('category.load_failed'))
  }
}

function handleInitializeError(error: unknown, requestId: number, requestIdRef: { current: number }, setters: CategorySetters, tRef: { current: Translate }) {
  if (requestId !== requestIdRef.current) return
  console.error('Failed to initialize categories:', error)
  setters.setPrimaryCategories([])
  setters.setSecondaryCategories([])
  setters.setSelectedMainCategoryId(null)
  Alert.alert(tRef.current('common.error'), tRef.current('category.load_failed'))
}

async function initializeCategories(rootCategoryId: number, requestId: number, requestIdRef: { current: number }, setters: CategorySetters, tRef: { current: Translate }) {
  try {
    const root = await fetchChildren(rootCategoryId)
    if (requestId !== requestIdRef.current) return
    setters.setPrimaryCategories(root)
    if (root.length === 0) {
      setters.setSelectedMainCategoryId(null)
      setters.setSecondaryCategories([])
      return
    }
    setters.setSelectedMainCategoryId(root[0].id)
    const second = await fetchChildren(root[0].id)
    if (requestId === requestIdRef.current) setters.setSecondaryCategories(second)
  } catch (error: unknown) {
    handleInitializeError(error, requestId, requestIdRef, setters, tRef)
  }
}

export function CategoryContainer({ rootCategoryId = 0, children }: CategoryContainerProps) {
  const [primaryCategories, setPrimaryCategories] = useState<CategoryVM[]>([]);
  const [secondaryCategories, setSecondaryCategories] = useState<CategoryVM[]>([]);
  const [selectedMainCategoryId, setSelectedMainCategoryId] = useState<number | null>(null);
  const requestIdRef = useRef(0)
  const { t } = useTranslation()
  const translateRef = useRef(t)
  translateRef.current = t
  const onMainCategorySelect = useCallback((categoryId: number) => {
    setSelectedMainCategoryId(categoryId)
    void selectMainCategory(categoryId, requestIdRef, setSecondaryCategories, t)
  }, [t])
  useEffect(() => {
    const requestId = ++requestIdRef.current
    void initializeCategories(rootCategoryId, requestId, requestIdRef, { setPrimaryCategories, setSecondaryCategories, setSelectedMainCategoryId }, translateRef)
    return () => { requestIdRef.current += 1 }
  }, [rootCategoryId])
  return <>{children({ primaryCategories, secondaryCategories, selectedMainCategoryId, onMainCategorySelect })}</>;
}
