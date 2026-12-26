function handleClearHistory(setProducts: SetProducts, t: Translate) {
  Alert.alert(t('common.tip'), t('browse_history.clear_confirm'), [
    { text: t('common.cancel'), style: 'cancel' },
    {
      text: t('browse_history.clear'),
      style: 'destructive',
      onPress: async () => {
        try {
          await apiClient.delete('/mall-user-service/member/readHistory/clear', {
            headers: { 'X-User-Id': String(DEFAULT_USER_ID) }
          })
          setProducts([])
          Alert.alert(t('common.success'), t('browse_history.clear_success'))
        } catch {
          Alert.alert(t('common.error'), t('browse_history.clear_failed'))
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
import { useRouter, useFocusEffect } from 'expo-router'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient } from '@/lib/api'
import { assertSuccess } from '@/lib/api/errors'

interface ReadHistoryItem {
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

async function fetchHistoryData(t: Translate): Promise<ReadHistoryItem[]> {
  const response = await apiClient.get<ApiResponse<ReadHistoryItem[]>>('/mall-user-service/member/readHistory/list')
  assertSuccess(response, t('browseHistory.loadFailed'))
  return Array.isArray(response.data) ? response.data : []
}

async function loadHistoryData(setProducts: React.Dispatch<React.SetStateAction<ReadHistoryItem[]>>, setLoading: React.Dispatch<React.SetStateAction<boolean>>, t: Translate) {
  setLoading(true)
  try {
    setProducts(await fetchHistoryData(t))
  } catch {
    Alert.alert(t('common.error'), t('browseHistory.loadFailed'))
  } finally {
    setLoading(false)
  }
}

async function deleteHistoryItem(productId: number, setProducts: React.Dispatch<React.SetStateAction<ReadHistoryItem[]>>, t: Translate, userId: number | null) {
  if (!userId) return
  try {
    const response = await apiClient.delete<ApiResponse<void>>('/mall-user-service/member/readHistory', {
      params: { productId }
    })
    assertSuccess(response, t('browseHistory.deleteFailed'))
    setProducts(previous => previous.filter(item => item.productId !== productId))
  } catch {
    Alert.alert(t('common.error'), t('browseHistory.deleteFailed'))
  }
}

function useBrowseHistoryState() {
  const [products, setProducts] = useState<ReadHistoryItem[]>([])
  const [loading, setLoading] = useState(true)
  return { products, setProducts, loading, setLoading }
}

function useBrowseHistoryController() {
  const { t } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const router = useRouter()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const state = useBrowseHistoryState()

  const loadHistory = useCallback(async () => {
    if (authLoading) return
    if (!userId) {
      state.setProducts([])
      state.setLoading(false)
      return
    }
    await loadHistoryData(state.setProducts, state.setLoading, t)
  }, [authLoading, state.setProducts, state.setLoading, t, userId])

  useFocusEffect(
    useCallback(() => {
      void loadHistory()
    }, [loadHistory])
  )

  const handleDelete = useCallback((productId: number) => {
    void deleteHistoryItem(productId, state.setProducts, t, userId)
  }, [state.setProducts, t, userId])

  const handleClear = useCallback(() => {
    if (!userId) return
    Alert.alert(t('browseHistory.clearConfirmTitle'), t('browseHistory.clearConfirmMessage'), [
      { text: t('common.cancel'), style: 'cancel' },
      {
        text: t('browseHistory.clear'),
        style: 'destructive',
        onPress: async () => {
          try {
            const response = await apiClient.delete<ApiResponse<void>>('/mall-user-service/member/readHistory/clear')
            assertSuccess(response, t('browseHistory.clearFailed'))
            state.setProducts([])
            Alert.alert(t('browseHistory.title'), t('browseHistory.clearSuccess'))
          } catch {
            Alert.alert(t('common.error'), t('browseHistory.clearFailed'))
          }
        }
      }
    ])
  }, [state.setProducts, t, userId])

  return {
    t,
    colors,
    ...state,
    handleDelete,
    handleClear,
    handleProductPress: (productId: number) => router.push({ pathname: '/product/[id]', params: { id: productId } }),
    handleBack: () => router.back()
  }
}

type HistoryController = ReturnType<typeof useBrowseHistoryController>

function HistoryHeader({ colors, handleBack, handleClear, showClear, t }: Pick<HistoryController, 'colors' | 'handleBack' | 'handleClear' | 't'> & { showClear: boolean }) {
  return (
    <View style={[styles.header, { borderBottomColor: colors.border }]}>
      <TouchableOpacity
        style={styles.backBtn}
        onPress={handleBack}
        accessibilityRole="button"
        accessibilityLabel={t('browseHistory.back')}
      >
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('browseHistory.title')}</Text>
      {showClear ? (
        <TouchableOpacity
          style={styles.clearBtn}
          onPress={handleClear}
          accessibilityRole="button"
          accessibilityLabel={t('browseHistory.clear')}
        >
          <Text style={{ color: colors.tint }}>{t('browseHistory.clear')}</Text>
        </TouchableOpacity>
      ) : (
        <View style={styles.headerRight} />
      )}
    </View>
  )
}

function LoadingView({ colors, handleBack, handleClear, t }: Pick<HistoryController, 'colors' | 'handleBack' | 'handleClear' | 't'>) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <HistoryHeader colors={colors} handleBack={handleBack} handleClear={handleClear} showClear={false} t={t} />
      <View style={styles.loadingContainer}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  )
}

function EmptyHistory({ colors, t }: Pick<HistoryController, 'colors' | 't'>) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="clock" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('browseHistory.empty')}</Text>
    </View>
  )
}

function ProductItem({ item, colors, handleProductPress, handleDelete, t }: Pick<HistoryController, 'colors' | 'handleProductPress' | 'handleDelete' | 't'> & { item: ReadHistoryItem }) {
  return (
    <View style={[styles.productItem, { backgroundColor: colors.card }]}>
      <TouchableOpacity
        style={styles.productPressable}
        onPress={() => item.productId != null && handleProductPress(item.productId)}
        accessibilityRole="button"
        accessibilityLabel={t('browseHistory.openProduct', { name: item.productName })}
      >
        <Image source={{ uri: item.productPic || 'https://via.placeholder.com/90' }} style={styles.productImage} accessibilityLabel={item.productName} />
        <View style={styles.productInfo}>
          <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>{item.productName}</Text>
          </View>
      </TouchableOpacity>
      <TouchableOpacity
        style={styles.deleteBtn}
        onPress={() => item.productId != null && handleDelete(item.productId)}
        accessibilityRole="button"
        accessibilityLabel={t('browseHistory.deleteProduct', { name: item.productName })}
      >
        <IconSymbol name="xmark.circle.fill" size={20} color="#FF3B30" />
      </TouchableOpacity>
    </View>
  )
}

function HistoryView(props: HistoryController) {
  const { colors, products, t } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <HistoryHeader {...props} showClear={products.length > 0} />
      {products.length === 0 ? (
        <EmptyHistory colors={colors} t={t} />
      ) : (
        <FlatList
          data={products}
          keyExtractor={item => String(item.id)}
          renderItem={({ item }) => <ProductItem item={item} colors={colors} handleProductPress={props.handleProductPress} handleDelete={props.handleDelete} t={t} />}
          contentContainerStyle={styles.listContent}
        />
      )}
    </SafeAreaView>
  )
}

export default function BrowseHistoryScreen() {
  const controller = useBrowseHistoryController()
  return controller.loading ? <LoadingView {...controller} /> : <HistoryView {...controller} />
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
  clearBtn: { padding: 8 },
  loadingContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center'
  },
  emptyContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
    paddingHorizontal: 40
  },
  emptyText: { marginTop: 12, fontSize: 14 },
  listContent: { padding: 12 },
  productItem: {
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
  deleteBtn: { padding: 8 }
})
