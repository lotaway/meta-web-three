function handleDeleteBrand(brandId: number, setBrands: SetBrands, t: Translate) {
  Alert.alert(t('common.tip'), t('brand_attention.remove_confirm'), [
    { text: t('common.cancel'), style: 'cancel' },
    {
      text: t('brand_attention.remove'),
      style: 'destructive',
      onPress: async () => {
        try {
          await apiClient.delete('/mall-user-service/member/attention', {
            params: { brandId },
            headers: { 'X-User-Id': String(DEFAULT_USER_ID) }
          })
          setBrands(prev => prev.filter(item => item.id !== brandId))
          Alert.alert(t('common.success'), t('brand_attention.remove_success'))
        } catch {
          Alert.alert(t('common.error'), t('brand_attention.remove_failed'))
        }
      }
    }
  ])
}import React, { useState, useCallback } from 'react'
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

async function fetchAttentionBrands(t: Translate): Promise<BrandItem[]> {
  const response = await apiClient.get<ApiResponse<BrandItem[]>>('/mall-user-service/member/attention/list')
  assertSuccess(response, t('brandAttention.loadFailed'))
  return Array.isArray(response.data) ? response.data : []
}

async function loadBrandsData(setBrands: React.Dispatch<React.SetStateAction<BrandItem[]>>, setLoading: React.Dispatch<React.SetStateAction<boolean>>, t: Translate) {
  setLoading(true)
  try {
    setBrands(await fetchAttentionBrands(t))
  } catch {
    Alert.alert(t('common.error'), t('brandAttention.loadFailed'))
  } finally {
    setLoading(false)
  }
}

async function deleteBrand(brandId: number, setBrands: React.Dispatch<React.SetStateAction<BrandItem[]>>, t: Translate, userId: number | null) {
  if (!userId) return
  try {
    const response = await apiClient.delete<ApiResponse<void>>('/mall-user-service/member/attention', {
      params: { brandId }
    })
    assertSuccess(response, t('brandAttention.deleteFailed'))
    setBrands(previous => previous.filter(item => item.brandId !== brandId))
  } catch {
    Alert.alert(t('common.error'), t('brandAttention.deleteFailed'))
  }
}

function useAttentionState() {
  const [brands, setBrands] = useState<BrandItem[]>([])
  const [loading, setLoading] = useState(true)
  return { brands, setBrands, loading, setLoading }
}

function useBrandAttentionController() {
  const { t } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const state = useAttentionState()

  const loadBrands = useCallback(async () => {
    if (authLoading) return
    if (!userId) {
      state.setBrands([])
      state.setLoading(false)
      return
    }
    await loadBrandsData(state.setBrands, state.setLoading, t)
  }, [authLoading, state.setBrands, state.setLoading, t, userId])

  useFocusEffect(
    useCallback(() => {
      void loadBrands()
    }, [loadBrands])
  )

  const handleDelete = useCallback((brandId: number) => {
    if (!userId) return
    Alert.alert(t('brandAttention.removeTitle'), t('brandAttention.removeConfirm'), [
      { text: t('common.cancel'), style: 'cancel' },
      {
        text: t('brandAttention.remove'),
        style: 'destructive',
        onPress: () => void deleteBrand(brandId, state.setBrands, t, userId)
      }
    ])
  }, [state.setBrands, t, userId])

  return {
    t,
    colors,
    ...state,
    handleDelete,
    handleBack: () => router.back()
  }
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
})async function loadBrandsData(isRefresh: boolean, state: AttentionState, userId: number | null) {
  if (state.loading || state.loadingMore) return;
  if (!userId) {
    state.setLoading(false);
    return;
  }
  if (!isRefresh && !state.hasMore) return;
  if (isRefresh) {
    state.setLoading(true);
    state.pageNumRef.current = 1;
  } else {
    state.setLoadingMore(true);
  }
  try {
    if (isRefresh) {
      const response = await memberAttentionApi.listAttention1({ xUserId: userId });
      const allBrands = response.data ? response.data as BrandItem[] : [];
      state.allBrandsRef.current = allBrands;
      state.setBrands(allBrands.slice(0, PAGE_SIZE));
      state.pageNumRef.current = 1;
      state.setHasMore(allBrands.length > PAGE_SIZE);
    } else {
      const start = state.pageNumRef.current * PAGE_SIZE;
      const nextPage = state.allBrandsRef.current.slice(start, start + PAGE_SIZE);
      state.setBrands(prev => [...prev, ...nextPage]);
      state.pageNumRef.current += 1;
      state.setHasMore(start + nextPage.length < state.allBrandsRef.current.length);
    }
  } catch {
    Alert.alert('Error', 'Failed to load brands.');
  } finally {
    state.setLoading(false);
    state.setLoadingMore(false);
  }
}

function handleDeleteBrand(brandId: number, state: AttentionState, userId: number | null, t: Translate) {
  if (!userId) return;
  Alert.alert(t('common.tip'), t('brand_attention.remove_confirm'), [
    { text: t('common.cancel'), style: 'cancel' },
    {
      text: t('brand_attention.remove'),
      style: 'destructive',
      onPress: async () => {
        try {
          await apiClient.delete('/mall-user-service/member/attention', {
            params: { brandId },
            headers: { 'X-User-Id': String(userId) }
          });
          state.allBrandsRef.current = state.allBrandsRef.current.filter(item => item.id !== brandId);
          state.setBrands(prev => prev.filter(item => item.id !== brandId));
          state.setHasMore(state.pageNumRef.current * PAGE_SIZE < state.allBrandsRef.current.length);
          Alert.alert(t('common.success'), t('brand_attention.remove_success'));
        } catch {
          Alert.alert(t('common.error'), t('brand_attention.remove_failed'));
        }
      }
    }
  ]);
}

function useAttentionState() {
  const [brands, setBrands] = useState<BrandItem[]>([])
  const [loading, setLoading] = useState(true)
  return { brands, setBrands, loading, setLoading }
}

function useBrandAttentionController() {
  const { t } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const state = useAttentionState()

  const loadBrands = useCallback(async () => {
    if (authLoading) return
    if (!userId) {
      state.setBrands([])
      state.setLoading(false)
      return
    }
    await loadBrandsData(state.setBrands, state.setLoading, t)
  }, [authLoading, state.setBrands, state.setLoading, t, userId])

  useFocusEffect(
    useCallback(() => {
      void loadBrands()
    }, [loadBrands])
  )

  const handleDelete = useCallback((brandId: number) => {
    if (!userId) return
    Alert.alert(t('brandAttention.removeTitle'), t('brandAttention.removeConfirm'), [
      { text: t('common.cancel'), style: 'cancel' },
      {
        text: t('brandAttention.remove'),
        style: 'destructive',
        onPress: () => void deleteBrand(brandId, state.setBrands, t, userId)
      }
    ])
  }, [state.setBrands, t, userId])

  return {
    t,
    colors,
    ...state,
    handleDelete,
    handleBack: () => router.back()
  }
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
