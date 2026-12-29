import React, { useState, useCallback, useRef } from 'react'
import {
  View,
  Text,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  Image,
  ActivityIndicator,
  Alert
} from 'react-native'
import { useRouter } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { useFocusEffect } from '@react-navigation/native'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient } from '@/lib/api'
import { assertSuccess } from '@/lib/api/errors'

interface ProductCollectionItem {
  id: number
  productId: number
  productName: string
  productPic: string
  createTime: string
}

interface ApiResponse<T> {
  code: string
  message?: string
  data: T
}

type AppColors = typeof Colors.light
type Translate = ReturnType<typeof useTranslation>['t']
type AppRouter = ReturnType<typeof useRouter>

async function fetchFavorites(t: Translate): Promise<ProductCollectionItem[]> {
  const response = await apiClient.get<ApiResponse<ProductCollectionItem[]>>('/mall-user-service/action/productCollection/list')
  assertSuccess(response, t('favorites.load_failed'))
  if (!Array.isArray(response.data)) throw new Error('Invalid favorites response')
  return response.data
}

async function loadFavoritesData(
  setFavorites: React.Dispatch<React.SetStateAction<ProductCollectionItem[]>>,
  setLoading: React.Dispatch<React.SetStateAction<boolean>>,
  t: Translate,
  isCurrent: () => boolean
) {
  setLoading(true)
  try {
    const favorites = await fetchFavorites(t)
    if (isCurrent()) setFavorites(favorites)
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Failed to load favorites:', error)
    Alert.alert(t('common.error'), t('favorites.load_failed'))
  } finally {
    if (isCurrent()) setLoading(false)
  }
}

async function removeFavorite(
  productId: number,
  setFavorites: React.Dispatch<React.SetStateAction<ProductCollectionItem[]>>,
  t: Translate,
  isCurrent: () => boolean
) {
  try {
    const response = await apiClient.delete<ApiResponse<void>>('/mall-user-service/action/productCollection/delete', {
      params: { productId }
    })
    assertSuccess(response, t('favorites.remove_failed'))
    if (isCurrent()) setFavorites(previous => previous.filter(item => item.productId !== productId))
  } catch (error: unknown) {
    console.error('Failed to remove favorite:', error)
    if (isCurrent()) Alert.alert(t('common.error'), t('favorites.remove_failed'))
  }
}

function useFavoritesState() {
  const [favorites, setFavorites] = useState<ProductCollectionItem[]>([])
  const [loading, setLoading] = useState(true)
  const requestIdRef = useRef(0)
  const activeUserIdRef = useRef<number | null | undefined>(undefined)
  return { favorites, setFavorites, loading, setLoading, requestIdRef, activeUserIdRef }
}

type FavoritesState = ReturnType<typeof useFavoritesState>

function createFavoritesLoadAction(authLoading: boolean, userId: number | null, state: FavoritesState, t: Translate) {
  return async () => {
    if (authLoading) return
    if (state.activeUserIdRef.current !== userId) {
      state.setFavorites([])
      state.activeUserIdRef.current = userId
    }
    if (!userId) {
      state.setFavorites([])
      state.setLoading(false)
      return
    }
    const requestId = ++state.requestIdRef.current
    await loadFavoritesData(state.setFavorites, state.setLoading, t, () => requestId === state.requestIdRef.current)
  }
}

function useFavoritesLoader(authLoading: boolean, userId: number | null, state: FavoritesState, t: Translate) {
  const loadFavorites = useCallback(createFavoritesLoadAction(authLoading, userId, state, t), [
    authLoading, state.setFavorites, state.setLoading, state.requestIdRef, state.activeUserIdRef, t, userId
  ])
  useFocusEffect(useCallback(() => {
    void loadFavorites()
    return () => { state.requestIdRef.current += 1 }
  }, [loadFavorites, state.requestIdRef]))
}

function useFavoritesActions(state: FavoritesState, userId: number | null, t: Translate, router: AppRouter) {
  const handleRemove = useCallback((productId: number) => {
    if (!userId) return
    void removeFavorite(productId, state.setFavorites, t, () => state.activeUserIdRef.current === userId)
  }, [state.setFavorites, t, userId])
  return {
    handleRemove,
    handleProductPress: (productId: number) => router.push({ pathname: '/product/[id]', params: { id: productId } }),
    handleBack: () => router.back(),
    handleGoShopping: () => router.replace('/(tabs)')
  }
}

function useFavoritesController() {
  const { t } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const router = useRouter()
  const colors = Colors[useColorScheme() ?? 'light']
  const state = useFavoritesState()
  useFavoritesLoader(authLoading, userId, state, t)
  const actions = useFavoritesActions(state, userId, t, router)
  return { t, router, colors, ...state, ...actions }
}

type FavoritesController = ReturnType<typeof useFavoritesController>

function FavoritesHeader({ colors, t, handleBack, withBorder }: Pick<FavoritesController, 'colors' | 't' | 'handleBack'> & { withBorder?: boolean }) {
  return (
    <View style={withBorder ? [styles.header, { borderBottomColor: colors.border }] : styles.header}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={handleBack}
        accessibilityRole="button"
        accessibilityLabel={t('auth.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('favorites.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

function LoadingView(props: FavoritesController) {
  const { colors } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <FavoritesHeader {...props} />
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  )
}

function EmptyFavorites({ colors, t, handleGoShopping }: Pick<FavoritesController, 'colors' | 't' | 'handleGoShopping'>) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="heart" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('favorites.empty')}</Text>
      <TouchableOpacity
        accessibilityRole="button"
        accessibilityLabel={t('favorites.go_shopping')}
        style={[styles.goShoppingBtn, { backgroundColor: colors.tint }]}
        onPress={handleGoShopping}
      >
        <Text style={styles.goShoppingBtnText}>{t('favorites.go_shopping')}</Text>
      </TouchableOpacity>
    </View>
  )
}

type FavoriteProductItemProps = Pick<FavoritesController, 'colors' | 't' | 'handleProductPress' | 'handleRemove'> & { item: ProductCollectionItem }

function FavoriteProductPressable({ item, colors, t, handleProductPress }: FavoriteProductItemProps) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('favorites.open_product', { name: item.productName })} style={styles.productPressable} onPress={() => handleProductPress(item.productId)}>
      <Image source={{ uri: item.productPic || 'https://via.placeholder.com/90' }} style={styles.productImage} accessible={false} />
      <View style={styles.productInfo}>
        <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>{item.productName}</Text>
      </View>
    </TouchableOpacity>
  )
}

function FavoriteProductRemoveButton({ item, t, handleRemove }: FavoriteProductItemProps) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('favorites.remove_product', { name: item.productName })} style={styles.removeBtn} onPress={() => handleRemove(item.productId)}>
      <IconSymbol name="heart.fill" size={20} color="#FF3B30" />
    </TouchableOpacity>
  )
}

function ProductItem(props: FavoriteProductItemProps) {
  return (
    <View style={[styles.productCard, { backgroundColor: props.colors.card }]}>
      <FavoriteProductPressable {...props} />
      <FavoriteProductRemoveButton {...props} />
    </View>
  )
}

function FavoritesView(props: FavoritesController) {
  const { colors, favorites } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <FavoritesHeader {...props} withBorder />
      {favorites.length === 0 ? (
        <EmptyFavorites {...props} />
      ) : (
        <FlatList
          data={favorites}
          keyExtractor={item => String(item.id)}
          renderItem={({ item }) => <ProductItem item={item} {...props} />}
          contentContainerStyle={styles.listContent}
        />
      )}
    </SafeAreaView>
  )
}

export default function FavoritesScreen() {
  const controller = useFavoritesController()
  return controller.loading ? <LoadingView {...controller} /> : <FavoritesView {...controller} />
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40
  },
  headerRight: { width: 40 },
  loadingContainer: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  emptyContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 40
  },
  emptyText: {
    marginTop: 12,
    fontSize: 14,
    marginBottom: 24
  },
  goShoppingBtn: {
    paddingHorizontal: 30,
    paddingVertical: 12,
    borderRadius: 24
  },
  goShoppingBtnText: { color: '#fff', fontSize: 16, fontWeight: '600' },
  listContent: { padding: 12 },
  productCard: {
    flexDirection: 'row',
    borderRadius: 12,
    padding: 12,
    marginBottom: 12,
    alignItems: 'center'
  },
  productPressable: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center'
  },
  productImage: {
    width: 90,
    height: 90,
    borderRadius: 8
  },
  productInfo: {
    flex: 1,
    marginLeft: 12
  },
  productName: {
    fontSize: 14,
    lineHeight: 20,
    marginBottom: 4
  },
  removeBtn: {
    padding: 8
  }
})
