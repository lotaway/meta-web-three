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

interface BrandItem {
  id: number
  brandId: number
  brandName: string
  brandLogo: string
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

async function fetchAttentionBrands(t: Translate): Promise<BrandItem[]> {
  const response = await apiClient.get<ApiResponse<BrandItem[]>>('/mall-user-service/member/attention/list')
  assertSuccess(response, t('brandAttention.loadFailed'))
  if (!Array.isArray(response.data)) throw new Error('Invalid brand attention response')
  return response.data
}

async function loadBrandsData(
  setBrands: React.Dispatch<React.SetStateAction<BrandItem[]>>,
  setLoading: React.Dispatch<React.SetStateAction<boolean>>,
  t: Translate,
  isCurrent: () => boolean
) {
  setLoading(true)
  try {
    const brands = await fetchAttentionBrands(t)
    if (isCurrent()) setBrands(brands)
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Failed to load followed brands:', error)
    Alert.alert(t('common.error'), t('brandAttention.loadFailed'))
  } finally {
    if (isCurrent()) setLoading(false)
  }
}

async function deleteBrand(brandId: number, setBrands: React.Dispatch<React.SetStateAction<BrandItem[]>>, t: Translate, userId: number | null, isCurrent: () => boolean) {
  if (!userId) return
  try {
    const response = await apiClient.delete<ApiResponse<void>>('/mall-user-service/member/attention', {
      params: { brandId }
    })
    assertSuccess(response, t('brandAttention.deleteFailed'))
    if (isCurrent()) setBrands(previous => previous.filter(item => item.brandId !== brandId))
  } catch (error: unknown) {
    console.error('Failed to unfollow brand:', error)
    if (isCurrent()) Alert.alert(t('common.error'), t('brandAttention.deleteFailed'))
  }
}

function useAttentionState() {
  const [brands, setBrands] = useState<BrandItem[]>([])
  const [loading, setLoading] = useState(true)
  const requestIdRef = useRef(0)
  const activeUserIdRef = useRef<number | null | undefined>(undefined)
  return { brands, setBrands, loading, setLoading, requestIdRef, activeUserIdRef }
}

type AttentionState = ReturnType<typeof useAttentionState>

function createBrandAttentionLoadAction(authLoading: boolean, userId: number | null, state: AttentionState, t: Translate) {
  return async () => {
    if (authLoading) return
    if (state.activeUserIdRef.current !== userId) {
      state.setBrands([])
      state.activeUserIdRef.current = userId
    }
    if (!userId) {
      state.setBrands([])
      state.setLoading(false)
      return
    }
    const requestId = ++state.requestIdRef.current
    await loadBrandsData(state.setBrands, state.setLoading, t, () => requestId === state.requestIdRef.current)
  }
}

function useBrandAttentionLoader(authLoading: boolean, userId: number | null, state: AttentionState, t: Translate) {
  const loadBrands = useCallback(createBrandAttentionLoadAction(authLoading, userId, state, t), [
    authLoading, state.setBrands, state.setLoading, state.requestIdRef, state.activeUserIdRef, t, userId
  ])
  useFocusEffect(useCallback(() => {
    void loadBrands()
    return () => { state.requestIdRef.current += 1 }
  }, [loadBrands, state.requestIdRef]))
}

function useBrandAttentionActions(state: AttentionState, userId: number | null, t: Translate, router: AppRouter) {
  const handleDelete = useCallback((brandId: number) => {
    if (!userId) return
    Alert.alert(t('brandAttention.removeTitle'), t('brandAttention.removeConfirm'), [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('brandAttention.remove'), style: 'destructive', onPress: () => void deleteBrand(brandId, state.setBrands, t, userId, () => state.activeUserIdRef.current === userId) }
    ])
  }, [state.setBrands, t, userId])
  return { handleDelete, handleBack: () => router.back() }
}

function useBrandAttentionController() {
  const { t } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const router = useRouter()
  const colors = Colors[useColorScheme() ?? 'light']
  const state = useAttentionState()
  useBrandAttentionLoader(authLoading, userId, state, t)
  const actions = useBrandAttentionActions(state, userId, t, router)
  return { t, colors, ...state, ...actions }
}

type AttentionController = ReturnType<typeof useBrandAttentionController>

function AttentionHeader({ colors, handleBack, t }: Pick<AttentionController, 'colors' | 'handleBack' | 't'>) {
  return (
    <View style={[styles.header, { borderBottomColor: colors.border }]}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={handleBack}
        accessibilityRole="button"
        accessibilityLabel={t('brandAttention.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('brandAttention.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

function LoadingView({ colors, handleBack, t }: Pick<AttentionController, 'colors' | 'handleBack' | 't'>) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <AttentionHeader colors={colors} handleBack={handleBack} t={t} />
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  )
}

function EmptyBrands({ colors, t }: Pick<AttentionController, 'colors' | 't'>) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="star" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('brandAttention.empty')}</Text>
    </View>
  )
}

function BrandItemRow({ item, colors, handleDelete, t }: Pick<AttentionController, 'colors' | 'handleDelete' | 't'> & { item: BrandItem }) {
  return (
    <View style={[styles.brandItem, { backgroundColor: colors.card }]}>
      <Image source={{ uri: item.brandLogo || 'https://via.placeholder.com/60' }} style={styles.brandLogo} accessibilityLabel={item.brandName} />
      <View style={styles.brandInfo}>
        <Text style={[styles.brandName, { color: colors.text }]}>{item.brandName}</Text>
      </View>
      <TouchableOpacity
        style={styles.deleteBtn}
        onPress={() => handleDelete(item.brandId)}
        accessibilityRole="button"
        accessibilityLabel={t('brandAttention.removeBrand', { name: item.brandName })}
      >
        <IconSymbol name="heart.fill" size={20} color="#FF3B30" />
      </TouchableOpacity>
    </View>
  )
}

function AttentionView(props: AttentionController) {
  const { colors, brands, t } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <AttentionHeader colors={colors} handleBack={props.handleBack} t={t} />
      {brands.length === 0 ? (
        <EmptyBrands colors={colors} t={t} />
      ) : (
        <FlatList
          data={brands}
          keyExtractor={item => String(item.id)}
          renderItem={({ item }) => <BrandItemRow item={item} colors={colors} handleDelete={props.handleDelete} t={t} />}
          contentContainerStyle={styles.listContent}
        />
      )}
    </SafeAreaView>
  )
}

export default function BrandAttentionScreen() {
  const controller = useBrandAttentionController()
  return controller.loading ? <LoadingView {...controller} /> : <AttentionView {...controller} />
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
  emptyText: { marginTop: 12, fontSize: 14 },
  listContent: { padding: 12 },
  brandItem: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 12,
    marginBottom: 12,
    borderRadius: 12
  },
  brandLogo: {
    width: 60,
    height: 60,
    borderRadius: 30
  },
  brandInfo: {
    flex: 1,
    marginLeft: 12
  },
  brandName: {
    fontSize: 16,
    fontWeight: '500',
    marginBottom: 4
  },
  deleteBtn: { padding: 8 }
})
