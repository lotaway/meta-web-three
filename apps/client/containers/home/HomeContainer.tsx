import React, { ReactNode, useEffect, useState, useCallback } from 'react'
import { toBrandItem, toProductItem, toAdvertiseItem, MallHomeContent, ProductItem } from '@/adapters/homeAdapter'
import { brandApi, categoryApi, productApi, advertiseApi, API_BASE_URL } from '@/api/generated'
import { ProductCategory } from '@/src/generated/api/models/ProductCategory'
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

function toCategoryItem(pc: ProductCategory): CategoryItem {
  return {
    id: pc.id ?? 0,
    name: pc.name ?? '',
    parentId: pc.parentId ?? 0,
  }
}

function toRecommendationProductItem(item: GeneratedRecommendationItem): ProductItem {
  return {
    id: Number(item.skuCode ?? 0),
    name: item.skuName || `Product #${item.skuCode}`,
    pic: '',
    price: 0,
    subTitle: item.score != null ? `Score: ${item.score.toFixed(2)}` : item.reason || undefined,
  }
}

export function HomeContainer({ children }: HomeContainerProps) {
  const { userId: authUserId } = useAuth()
  const userId = authUserId
  const [mallHomeData, setMallHomeData] = useState<MallHomeContent | null>(null)
  const [isDataLoaded, setIsDataLoaded] = useState(false)

  const fetchProductCategoryList = async (parentId: number): Promise<{ data: CategoryItem[] }> => {
    const response = await categoryApi.viewChildren({ parentId })
    return { data: response.data?.map(toCategoryItem) ?? [] }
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
          recommendationHooks.recordBehavior(userId, 'home', 'VIEW').catch(() => {})
        } catch {
          try {
            const fallbackRes = await productApi.listProducts({ keyword: 'hot' })
            recommendedProductList = (fallbackRes.data ?? []).map(toProductItem)
          } catch {
            recommendedProductList = []
          }
        }

        let flashPromotion = null
        try {
          const flashRes = await fetch(`${API_BASE_URL}/mall-trade-service/flash/current`)
          const flashData = await flashRes.json()
          const promotions: any[] = flashData?.data ?? []
          if (promotions.length > 0) {
            const sessions: any[] = promotions[0]?.sessions ?? []
            const productList = sessions.flatMap((s: any) =>
              (s.products ?? []).map((p: any) => ({
                id: p.productId,
                productId: p.productId,
                name: p.productName ?? '',
                pic: p.productPic ?? '',
                price: p.flashPromotionPrice ?? 0,
              }))
            )
            if (productList.length > 0) {
              const firstSession = sessions[0]
              flashPromotion = {
                productList,
                startTime: firstSession?.startTime,
                endTime: firstSession?.endTime,
              }
            }
          }
        } catch {
        }

        setMallHomeData({
          advertiseList: (advertiseRes.data ?? []).map(toAdvertiseItem),
          brandList: (brandRes.data ?? []).map(toBrandItem),
          homeFlashPromotion: flashPromotion,
          newProductList: (newRes.data ?? []).map(toProductItem),
          hotProductList: (hotRes.data ?? []).map(toProductItem),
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
