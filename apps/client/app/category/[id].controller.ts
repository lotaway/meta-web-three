import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Alert } from 'react-native'
import { useLocalSearchParams, router } from 'expo-router'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { productApi, categoryApi } from '@/api/generated'
import type { ProductDTO } from '@/src/generated/api/models'
import { withRequiredIds, type WithRequiredId } from '@/adapters/requiredId'
import type { CategoryVM } from '@/containers/category/CategoryContainer'

export type SortType = 'comprehensive' | 'sales' | 'price-asc' | 'price-desc'
type RouteId = string | string[] | undefined
type Translate = ReturnType<typeof useTranslation>['t']
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type SetProducts = React.Dispatch<React.SetStateAction<ProductDTOWithId[]>>
type SetCateList = React.Dispatch<React.SetStateAction<CategoryVM[]>>
type PageRef = React.MutableRefObject<number>
export type ProductDTOWithId = WithRequiredId<ProductDTO>

const SORT_PARAM_BY_TYPE: Record<SortType, number> = {
  comprehensive: 0,
  sales: 1,
  'price-asc': 2,
  'price-desc': 3
}

function getSortParam(sortType: SortType) {
  return SORT_PARAM_BY_TYPE[sortType]
}

export function getProductColumns(width: number) {
  if (width >= 900) return 4
  if (width >= 600) return 3
  return 2
}

export function getProductCardWidth(width: number) {
  const columns = getProductColumns(width)
  return (width - 24 - (columns - 1) * 12) / columns
}

function parseCategoryId(id: RouteId): number | null {
  const raw = Array.isArray(id) ? id[0] : id
  const value = Number(raw)
  return Number.isSafeInteger(value) && value > 0 ? value : null
}

function mapCategoryItems(items: NonNullable<Awaited<ReturnType<typeof categoryApi.viewChildren>>['data']>) {
  return withRequiredIds(items).map(item => ({
    id: item.id,
    name: item.name ?? '',
    icon: item.icon ?? undefined,
    parentId: item.parentId ?? 0
  }))
}

function reportCategoryLoadFailure(error: unknown, t: Translate) {
  console.error('Load category list failed:', error)
  Alert.alert(t('common.error'), t('category.load_failed'))
}

async function loadCategoryListData(id: RouteId, t: Translate, setCateList: SetCateList, isCurrent: () => boolean) {
  try {
    const categoryId = parseCategoryId(id)
    const parentId = categoryId ? Math.floor(categoryId / 100) * 100 : 0
    const response = await categoryApi.viewChildren({ parentId })
    if (isCurrent()) setCateList(mapCategoryItems(response.data))
  } catch (error: unknown) {
    if (isCurrent()) reportCategoryLoadFailure(error, t)
  }
}

async function fetchProductsData(
  selectedCateId: number | null,
  sortType: SortType,
  pageNum: number,
  pageSize: number
): Promise<ProductDTOWithId[]> {
  const response = await productApi.searchProducts({
    categoryId: selectedCateId ?? undefined,
    sort: getSortParam(sortType),
    pageNum,
    pageSize
  })
  if (!Array.isArray(response.data)) throw new TypeError('Invalid product search response')
  return withRequiredIds(response.data)
}

interface CategoryStateData {
  products: ProductDTOWithId[]
  setProducts: SetProducts
  cateList: CategoryVM[]
  setCateList: SetCateList
  loading: boolean
  setLoading: SetBoolean
  loadingMore: boolean
  setLoadingMore: SetBoolean
  hasMore: boolean
  setHasMore: SetBoolean
  sortType: SortType
  setSortType: React.Dispatch<React.SetStateAction<SortType>>
  cateMaskVisible: boolean
  setCateMaskVisible: SetBoolean
  selectedCateId: number | null
  setSelectedCateId: React.Dispatch<React.SetStateAction<number | null>>
}

function useCategoryDataState(id: RouteId): CategoryStateData {
  const [products, setProducts] = useState<ProductDTOWithId[]>([])
  const [cateList, setCateList] = useState<CategoryVM[]>([])
  const [loading, setLoading] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const [hasMore, setHasMore] = useState(true)
  const [sortType, setSortType] = useState<SortType>('comprehensive')
  const [cateMaskVisible, setCateMaskVisible] = useState(false)
  const [selectedCateId, setSelectedCateId] = useState<number | null>(() => parseCategoryId(id))
  return { products, setProducts, cateList, setCateList, loading, setLoading, loadingMore, setLoadingMore, hasMore, setHasMore, sortType, setSortType, cateMaskVisible, setCateMaskVisible, selectedCateId, setSelectedCateId }
}

interface CategoryPagingState {
  pageNumRef: PageRef
  pageSize: number
  loadingRef: React.MutableRefObject<boolean>
  loadingMoreRef: React.MutableRefObject<boolean>
  hasMoreRef: React.MutableRefObject<boolean>
  requestIdRef: React.MutableRefObject<number>
  categoryRequestIdRef: React.MutableRefObject<number>
}

function useCategoryPagingState(): CategoryPagingState {
  return {
    pageNumRef: useRef(1),
    pageSize: 10,
    loadingRef: useRef(false),
    loadingMoreRef: useRef(false),
    hasMoreRef: useRef(true),
    requestIdRef: useRef(0),
    categoryRequestIdRef: useRef(0)
  }
}

function useCategoryListState() {
  const { id } = useLocalSearchParams<{ id?: string | string[] }>()
  const state = { id, ...useCategoryDataState(id), ...useCategoryPagingState() }
  useEffect(() => {
    state.requestIdRef.current += 1
    state.loadingRef.current = false
    state.loadingMoreRef.current = false
    state.setLoading(false)
    state.setLoadingMore(false)
    state.setSelectedCateId(parseCategoryId(id))
    state.setProducts([])
    state.pageNumRef.current = 1
    state.hasMoreRef.current = true
    state.setHasMore(true)
  }, [id, state.requestIdRef, state.loadingRef, state.loadingMoreRef, state.setLoading, state.setLoadingMore, state.setSelectedCateId, state.setProducts, state.pageNumRef, state.hasMoreRef, state.setHasMore])
  return state
}

type CategoryState = ReturnType<typeof useCategoryListState>

interface LoadProductDeps {
  loadingRef: React.MutableRefObject<boolean>
  loadingMoreRef: React.MutableRefObject<boolean>
  hasMoreRef: React.MutableRefObject<boolean>
  requestIdRef: React.MutableRefObject<number>
  setLoading: SetBoolean
  setLoadingMore: SetBoolean
  pageNumRef: PageRef
  fetchProducts: (pageNum: number) => Promise<ProductDTOWithId[]>
  updateProductState: (products: ProductDTOWithId[], refresh: boolean) => void
  t: Translate
}

function beginProductRefresh(deps: LoadProductDeps) {
  deps.loadingRef.current = true
  deps.loadingMoreRef.current = false
  deps.setLoading(true)
  deps.setLoadingMore(false)
  deps.pageNumRef.current = 1
}

function beginProductPage(deps: LoadProductDeps) {
  deps.loadingMoreRef.current = true
  deps.setLoadingMore(true)
}

function beginProductLoad(isRefresh: boolean, deps: LoadProductDeps): number | null {
  if (!isRefresh && (deps.loadingRef.current || deps.loadingMoreRef.current || !deps.hasMoreRef.current)) return null
  const requestId = ++deps.requestIdRef.current
  if (isRefresh) beginProductRefresh(deps)
  else beginProductPage(deps)
  return requestId
}

function finishProductLoad(requestId: number, deps: LoadProductDeps) {
  if (requestId !== deps.requestIdRef.current) return
  deps.loadingRef.current = false
  deps.loadingMoreRef.current = false
  deps.setLoading(false)
  deps.setLoadingMore(false)
}

function reportProductLoadFailure(error: unknown, requestId: number, deps: LoadProductDeps) {
  if (requestId !== deps.requestIdRef.current) return
  console.error('Load products failed:', error)
  Alert.alert(deps.t('common.error'), deps.t('category.products_load_failed'))
}

async function loadProductList(isRefresh: boolean, deps: LoadProductDeps) {
  const requestId = beginProductLoad(isRefresh, deps)
  if (requestId === null) return
  try {
    const products = await deps.fetchProducts(deps.pageNumRef.current)
    if (requestId === deps.requestIdRef.current) deps.updateProductState(products, isRefresh)
  } catch (error: unknown) {
    reportProductLoadFailure(error, requestId, deps)
  } finally {
    finishProductLoad(requestId, deps)
  }
}

function updateProductListState(newProducts: ProductDTOWithId[], isRefresh: boolean, state: CategoryState) {
  state.setProducts(previous => isRefresh ? newProducts : [...previous, ...newProducts])
  state.hasMoreRef.current = newProducts.length >= state.pageSize
  state.setHasMore(state.hasMoreRef.current)
  state.pageNumRef.current += 1
}

function createLoadProductDeps(state: CategoryState, t: Translate): LoadProductDeps {
  return {
    loadingRef: state.loadingRef,
    loadingMoreRef: state.loadingMoreRef,
    hasMoreRef: state.hasMoreRef,
    requestIdRef: state.requestIdRef,
    setLoading: state.setLoading,
    setLoadingMore: state.setLoadingMore,
    pageNumRef: state.pageNumRef,
    fetchProducts: pageNum => fetchProductsData(state.selectedCateId, state.sortType, pageNum, state.pageSize),
    updateProductState: (products, refresh) => updateProductListState(products, refresh, state),
    t
  }
}

function useCategoryDataLoader(state: CategoryState, t: Translate) {
  const loadCateList = useCallback(async () => {
    const requestId = ++state.categoryRequestIdRef.current
    await loadCategoryListData(state.id, t, state.setCateList, () => requestId === state.categoryRequestIdRef.current)
  }, [state.id, state.setCateList, state.categoryRequestIdRef, t])
  useEffect(() => {
    void loadCateList()
    return () => {
      state.categoryRequestIdRef.current += 1
    }
  }, [loadCateList, state.categoryRequestIdRef])
  return loadCateList
}

function useProductListLoader(state: CategoryState, t: Translate) {
  const stateRef = useRef(state)
  stateRef.current = state
  const loadProducts = useCallback((isRefresh = false) => loadProductList(isRefresh, createLoadProductDeps(stateRef.current, t)), [state.selectedCateId, state.sortType, t])
  useEffect(() => {
    void loadProducts(true)
    return () => {
      state.requestIdRef.current += 1
    }
  }, [loadProducts, state.requestIdRef])
  return loadProducts
}

function useCategoryListActions(state: CategoryState) {
  const { t } = useTranslation()
  const loadCateList = useCategoryDataLoader(state, t)
  const loadProducts = useProductListLoader(state, t)
  return { loadCateList, loadProducts }
}

function resetCategoryProducts(state: CategoryState) {
  state.setProducts([])
  state.pageNumRef.current = 1
  state.hasMoreRef.current = true
  state.setHasMore(true)
}

function resolveNextSortType(type: SortType, current: SortType): SortType {
  return type === 'price-asc' && current === 'price-asc' ? 'price-desc' : type
}

function createCategoryHandlers(state: CategoryState) {
  return {
    handleCateChange: (cateId: number) => {
      state.setSelectedCateId(cateId)
      state.setCateMaskVisible(false)
      resetCategoryProducts(state)
    },
    handleSortChange: (type: SortType) => {
      state.setSortType(resolveNextSortType(type, state.sortType))
      resetCategoryProducts(state)
    },
    handleProductPress: (productId: number) => router.push({ pathname: '/product/[id]', params: { id: productId } })
  }
}

function useCategoryListController() {
  const { t } = useTranslation()
  const colors = Colors[useColorScheme() ?? 'light']
  const state = useCategoryListState()
  const actions = useCategoryListActions(state)
  return { t, colors, ...state, ...actions, ...createCategoryHandlers(state) }
}

export type CategoryListController = ReturnType<typeof useCategoryListController>
