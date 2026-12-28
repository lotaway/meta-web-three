import React, { type ReactNode, useEffect, useState, useCallback } from 'react'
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

export function HomeContainer({ children }: HomeContainerProps) {
  const { userId: authUserId } = useAuth()
  const userId = authUserId
  const [mallHomeData, setMallHomeData] = useState<MallHomeContent | null>(null)
  const [isDataLoaded, setIsDataLoaded] = useState(false)

  const fetchProductCategoryList = async (parentId: number): Promise<{ data: CategoryItem[] }> => {
    const response = await categoryApi.viewChildren({ parentId })
    return { data: (response.data ?? []).map(toCategoryItem).filter(isPresent) }
  }

  useEffect(() => {
    const loadMallContent = async () => {
      try {
        const [advertiseRes, brandRes, newRes, hotRes] = await Promise.all([
          advertiseApi.listAvailable(),
          brandApi.list(),
          productApi.listProducts({ keyword: 'new' }),
          productApi.listProducts({ keyword: 'hot' }),
        ])

        let recommendedProductList: ProductItem[] = []
        try {
          if (!userId) throw new Error('Authentication required for personalized recommendations')
          const recData = await recommendationHooks.generateRecommendation(userId, 'home', 'HYBRID', 10)
          const items = recData.generateRecommendation?.items ?? []
          recommendedProductList = items
            .filter((item): item is GeneratedRecommendationItem => item !== null)
            .map(toRecommendationProductItem)
            .filter(isPresent)
          recommendationHooks.recordBehavior(userId, 'home', 'VIEW').catch(() => {})
        } catch {
          try {
            const fallbackRes = await productApi.listProducts({ keyword: 'hot' })
            recommendedProductList = (fallbackRes.data ?? []).map(toProductItem).filter(isPresent)
          } catch {
            recommendedProductList = []
          }
        }

        let flashPromotion: FlashPromotion | null = null
        try {
          const flashResponse = await fetch(`${API_BASE_URL}/mall-trade-service/flash/current`)
          if (flashResponse.ok) {
            const payload: unknown = await flashResponse.json()
            if (typeof payload === 'object' && payload !== null && 'data' in payload) {
              flashPromotion = toFlashPromotion(payload.data)
            }
          }
        } catch {
          flashPromotion = null
        }

        setMallHomeData({
          advertiseList: (advertiseRes.data ?? []).map(toAdvertiseItem).filter(isPresent),
          brandList: (brandRes.data ?? []).map(toBrandItem).filter(isPresent),
          homeFlashPromotion: flashPromotion,
          newProductList: (newRes.data ?? []).map(toProductItem).filter(isPresent),
          hotProductList: (hotRes.data ?? []).map(toProductItem).filter(isPresent),
          recommendedProductList,
          subjectList: [],
        })
      } catch {
        setMallHomeData({
          advertiseList: [],
          brandList: [],
          homeFlashPromotion: null,
          newProductList: [],
          hotProductList: [],
          recommendedProductList: [],
          subjectList: [],
        })
      } finally {
        setIsDataLoaded(true)
      }
    }

    loadMallContent()
  }, [userId])

  const onRecommendProductPress = useCallback((productId: number) => {
    if (userId) recommendationHooks.recordBehavior(userId, String(productId), 'CLICK').catch(() => {})
    router.push({ pathname: '/product/[id]', params: { id: productId } })
  }, [userId])

  return <>{children({ mallHomeData, isDataLoaded, fetchProductCategoryList, onRecommendProductPress })}</>
}
