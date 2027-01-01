import React, { type ReactNode, useEffect, useState, useCallback, useRef } from 'react'
import { toBrandItem, toProductItem, toAdvertiseItem, toFlashPromotion, type MallHomeContent, type ProductItem, type FlashPromotion } from '@/adapters/homeAdapter'
import { brandApi, categoryApi, productApi, advertiseApi, API_BASE_URL } from '@/api/generated'
import type { ProductCategory } from '@/src/generated/api/models/ProductCategory'
import { recommendationHooks } from '@/lib/api/graphql-hooks'
import { useAuth } from '@/contexts/AuthContext'
import { router } from 'expo-router'
type GeneratedRecommendation = NonNullable<Awaited<ReturnType<typeof recommendationHooks.generateRecommendation>>['generateRecommendation']>
type GeneratedRecommendationItem = NonNullable<NonNullable<GeneratedRecommendation['items']>[number]>

export interface CategoryItem {
  id: number
  name: string
  parentId: number
}

export interface HomeContainerState {
  mallHomeData: MallHomeContent | null
  isDataLoaded: boolean
  fetchProductCategoryList: (parentId: number) => Promise<{ data: CategoryItem[] }>
  onRecommendProductPress: (productId: number) => void
}

interface HomeContainerProps {
  children: (state: HomeContainerState) => ReactNode
}

function toCategoryItem(pc: ProductCategory): CategoryItem | null {
  const id = pc.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    name: pc.name ?? '',
    parentId: pc.parentId ?? 0,
  }
}

function toRecommendationProductItem(item: GeneratedRecommendationItem): ProductItem | null {
  const id = Number(item.skuCode)
  if (!Number.isSafeInteger(id) || id <= 0) return null
  return {
    id,
    name: item.skuName || `Product #${item.skuCode}`,
    pic: '',
    price: 0,
    subTitle: item.score != null ? `Score: ${item.score.toFixed(2)}` : item.reason || undefined,
  }
}

function isPresent<T>(value: T | null): value is T {
  return value !== null
}

async function loadFallbackRecommendations(error: unknown): Promise<ProductItem[]> {
  console.warn('Personalized recommendations unavailable:', error)
  try {
    const fallbackRes = await productApi.listProducts({ keyword: 'hot' })
    return (fallbackRes.data ?? []).map(toProductItem).filter(isPresent)
  } catch (fallbackError: unknown) {
    console.error('Failed to load fallback recommendations:', fallbackError)
    return []
  }
}

async function loadRecommendedProducts(userId: number | null): Promise<ProductItem[]> {
  try {
    if (!userId) throw new Error('Authentication required for personalized recommendations')
    const recData = await recommendationHooks.generateRecommendation(userId, 'home', 'HYBRID', 10)
    const items = recData.generateRecommendation?.items ?? []
    const products = items.filter((item): item is GeneratedRecommendationItem => item !== null).map(toRecommendationProductItem).filter(isPresent)
    recommendationHooks.recordBehavior(userId, 'home', 'VIEW').catch((error: unknown) => {
      console.warn('Failed to record home recommendation view:', error)
    })
    return products
  } catch (error: unknown) {
    return loadFallbackRecommendations(error)
  }
}

async function loadFlashPromotion(): Promise<FlashPromotion | null> {
  try {
    const flashResponse = await fetch(`${API_BASE_URL}/mall-trade-service/flash/current`)
    if (!flashResponse.ok) return null
    const payload: unknown = await flashResponse.json()
    if (typeof payload !== 'object' || payload === null || !('data' in payload)) return null
    return toFlashPromotion(payload.data)
  } catch (error: unknown) {
    console.warn('Failed to load flash promotion:', error)
    return null
  }
}

function emptyMallHomeContent(): MallHomeContent {
  return { advertiseList: [], brandList: [], homeFlashPromotion: null, newProductList: [], hotProductList: [], recommendedProductList: [], subjectList: [] }
}

async function loadMallHomeContent(userId: number | null): Promise<MallHomeContent> {
  const [advertiseRes, brandRes, newRes, hotRes] = await Promise.all([
    advertiseApi.listAvailable(),
    brandApi.list(),
    productApi.listProducts({ keyword: 'new' }),
    productApi.listProducts({ keyword: 'hot' }),
  ])
  const recommendedProductList = await loadRecommendedProducts(userId)
  const flashPromotion = await loadFlashPromotion()
  return {
    advertiseList: (advertiseRes.data ?? []).map(toAdvertiseItem).filter(isPresent),
    brandList: (brandRes.data ?? []).map(toBrandItem).filter(isPresent),
    homeFlashPromotion: flashPromotion,
    newProductList: (newRes.data ?? []).map(toProductItem).filter(isPresent),
    hotProductList: (hotRes.data ?? []).map(toProductItem).filter(isPresent),
    recommendedProductList,
    subjectList: [],
  }
}

async function loadMallHomeContentSafely(userId: number | null): Promise<MallHomeContent> {
  try {
    return await loadMallHomeContent(userId)
  } catch (error: unknown) {
    console.error('Failed to load home content:', error)
    return emptyMallHomeContent()
  }
}

function useMallHomeContent(userId: number | null, requestIdRef: { current: number }, setMallHomeData: (value: MallHomeContent | null) => void, setIsDataLoaded: (value: boolean) => void) {
  useEffect(() => {
    const requestId = ++requestIdRef.current
    const isCurrent = () => requestId === requestIdRef.current
    setMallHomeData(null)
    setIsDataLoaded(false)
    void loadMallHomeContentSafely(userId).then(content => {
      if (!isCurrent()) return
      setMallHomeData(content)
      setIsDataLoaded(true)
    })
    return () => { requestIdRef.current += 1 }
  }, [userId])
}

export function HomeContainer({ children }: HomeContainerProps) {
  const { userId } = useAuth()
  const [mallHomeData, setMallHomeData] = useState<MallHomeContent | null>(null)
  const [isDataLoaded, setIsDataLoaded] = useState(false)
  const requestIdRef = useRef(0)
  const fetchProductCategoryList = async (parentId: number): Promise<{ data: CategoryItem[] }> => {
    const response = await categoryApi.viewChildren({ parentId })
    return { data: (response.data ?? []).map(toCategoryItem).filter(isPresent) }
  }
  useMallHomeContent(userId, requestIdRef, setMallHomeData, setIsDataLoaded)
  const onRecommendProductPress = useCallback((productId: number) => {
    if (userId) recommendationHooks.recordBehavior(userId, String(productId), 'CLICK').catch((error: unknown) => {
      console.warn('Failed to record recommendation click:', error)
    })
    router.push({ pathname: '/product/[id]', params: { id: productId } })
  }, [userId])
  return <>{children({ mallHomeData, isDataLoaded, fetchProductCategoryList, onRecommendProductPress })}</>
}
