import React, { useState, useCallback, useRef } from 'react';
import {
  View,
  Text,
  Alert,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  Image,
  ActivityIndicator,
} from 'react-native';
import { useRouter } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useTranslation } from 'react-i18next';
import { useFocusEffect } from '@react-navigation/native';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { brandApi } from '@/api/generated';
import type { Brand } from '@/src/generated/api/models/Brand';
import { withRequiredIds, type WithRequiredId } from '@/adapters/requiredId';

const PAGE_SIZE = 10;

type AppColors = typeof Colors.light;
type AppRouter = ReturnType<typeof useRouter>;
type Translate = ReturnType<typeof useTranslation>['t'];
type BrandWithId = WithRequiredId<Brand>;
type SetBrands = React.Dispatch<React.SetStateAction<BrandWithId[]>>;
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>;
type PageRef = React.MutableRefObject<number>;

async function fetchBrandsData(pageNum: number): Promise<BrandWithId[]> {
  const response = await brandApi.recommendList({ pageNum, pageSize: PAGE_SIZE })
  if (!Array.isArray(response.data)) throw new Error('Invalid brand list response')
  return withRequiredIds(response.data)
}

function applyBrandsPage(newBrands: BrandWithId[], isRefresh: boolean, state: BrandListState) {
  if (isRefresh) state.setBrands(newBrands)
  else state.setBrands(prev => [...prev, ...newBrands])
  state.hasMoreRef.current = newBrands.length >= PAGE_SIZE
  state.setHasMore(state.hasMoreRef.current)
  state.pageNumRef.current += 1
}

async function loadBrandsData(
  isRefresh: boolean,
  state: BrandListState,
  t: Translate,
  isCurrent: () => boolean
) {
  if (state.loadingRef.current || state.loadingMoreRef.current) return
  if (!isRefresh && !state.hasMoreRef.current) return
  if (isRefresh) {
    state.loadingRef.current = true
    state.setLoading(true)
    state.pageNumRef.current = 1
  } else {
    state.loadingMoreRef.current = true
    state.setLoadingMore(true)
  }
  try {
    const newBrands = await fetchBrandsData(state.pageNumRef.current)
    if (isCurrent()) applyBrandsPage(newBrands, isRefresh, state)
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Failed to load brands:', error)
    Alert.alert(t('common.error'), t('brand.load_failed'))
  } finally {
    if (isCurrent()) {
      state.loadingRef.current = false
      state.loadingMoreRef.current = false
      state.setLoading(false)
      state.setLoadingMore(false)
    }
  }
}

function useBrandListState() {
  const [brands, setBrands] = useState<BrandWithId[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [hasMore, setHasMore] = useState(true);
  const pageNumRef = useRef(1);
  const requestIdRef = useRef(0);
  const loadingRef = useRef(false);
  const loadingMoreRef = useRef(false);
  const hasMoreRef = useRef(true);
  return { brands, setBrands, loading, setLoading, loadingMore, setLoadingMore, hasMore, setHasMore, pageNumRef, requestIdRef, loadingRef, loadingMoreRef, hasMoreRef };
}

type BrandListState = ReturnType<typeof useBrandListState>;

function createBrandListActions(state: BrandListState, router: AppRouter) {
  return {
    handleBrandPress: (id: number) => router.push({ pathname: '/brand/[id]', params: { id } }),
    handleBack: () => router.back(),
  };
}

type BrandListActions = ReturnType<typeof createBrandListActions>;

function useBrandListController() {
  const { t } = useTranslation();
  const router = useRouter();
  const colorScheme = useColorScheme() ?? 'light';
  const colors = Colors[colorScheme];
  const state = useBrandListState();
  const loadBrands = useCallback(async (isRefresh = false) => {
    if (state.loadingRef.current || state.loadingMoreRef.current) return
    if (!isRefresh && !state.hasMoreRef.current) return
    const requestId = ++state.requestIdRef.current
    await loadBrandsData(
      isRefresh,
      state,
      t,
      () => requestId === state.requestIdRef.current
    )
  }, [state.setBrands, state.setHasMore, state.setLoading, state.setLoadingMore, state.pageNumRef, state.requestIdRef, state.loadingRef, state.loadingMoreRef, state.hasMoreRef, state.setLoading, state.setLoadingMore, t])
  useFocusEffect(
    useCallback(() => {
      void loadBrands(true)
      return () => {
        state.requestIdRef.current += 1
        state.loadingRef.current = false
        state.loadingMoreRef.current = false
        state.setLoading(false)
        state.setLoadingMore(false)
      }
    }, [loadBrands, state.requestIdRef])
  );
  return { t, router, colors, ...state, loadBrands, ...createBrandListActions(state, router) };
}

interface BrandListViewProps extends BrandListState, BrandListActions {
  t: Translate;
  router: AppRouter;
  colors: AppColors;
  loadBrands: (isRefresh?: boolean) => Promise<void>;
}

function BrandHeader({ colors, handleBack, withBorder }: Pick<BrandListViewProps, 'colors' | 'handleBack'> & { withBorder?: boolean }) {
  const { t } = useTranslation()
  return (
    <View style={withBorder ? [styles.header, { borderBottomColor: colors.border }] : styles.header}>
      <TouchableOpacity style={styles.backBtn} onPress={handleBack} accessibilityRole="button" accessibilityLabel={t('auth.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text accessibilityRole="header" style={[styles.headerTitle, { color: colors.text }]}>{t('brand.list_title')}</Text>
      <View style={styles.headerRight} />
    </View>
  );
}

function LoadingView(props: BrandListViewProps) {
  const { colors } = props;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <BrandHeader {...props} />
      <View style={styles.center}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  );
}

function EmptyBrands({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.center}>
      <IconSymbol name="bag" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('brand.empty')}</Text>
    </View>
  );
}

function BrandItemRow({ item, colors, t, handleBrandPress }: Pick<BrandListViewProps, 'colors' | 't' | 'handleBrandPress'> & { item: BrandWithId }) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('brand.item_accessibility', { name: item.name, count: item.productCount ?? 0 })} style={[styles.brandItem, { backgroundColor: colors.card }]} onPress={() => handleBrandPress(item.id)} activeOpacity={0.7}>
      <Image accessible accessibilityLabel={item.name} source={{ uri: item.logo || 'https://via.placeholder.com/80' }} style={styles.brandLogo} resizeMode="contain" />
      <View style={styles.brandInfo}>
        <Text style={[styles.brandName, { color: colors.text }]}>{item.name}</Text>
        <Text style={[styles.productCount, { color: colors.textSecondary }]}>
          {t('brand.product_count', { count: item.productCount ?? 0 })}
        </Text>
      </View>
      <IconSymbol name="chevron.right" size={16} color={colors.textSecondary} />
    </TouchableOpacity>
  );
}

function ListFooter({ loadingMore, hasMore, brands, colors, t }: Pick<BrandListViewProps, 'loadingMore' | 'hasMore' | 'brands' | 'colors' | 't'>) {
  if (loadingMore) return <View style={styles.footer}><ActivityIndicator size="small" color={colors.tint} /></View>;
  if (!hasMore && brands.length > 0) return <View style={styles.footer}><Text style={{ color: colors.textSecondary }}>{t('common.no_more_data')}</Text></View>;
  return null;
}

function BrandListView(props: BrandListViewProps) {
  const { colors, brands, loadBrands, t, handleBrandPress } = props;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <BrandHeader {...props} withBorder />
      {brands.length === 0 ? <EmptyBrands colors={colors} t={t} /> : (
        <FlatList
          data={brands} keyExtractor={(item) => String(item.id)}
          renderItem={({ item }) => <BrandItemRow item={item} colors={colors} t={t} handleBrandPress={handleBrandPress} />}
          contentContainerStyle={styles.listContent}
          onEndReached={() => loadBrands(false)} onEndReachedThreshold={0.5}
          ListFooterComponent={<ListFooter {...props} />}
        />
      )}
    </SafeAreaView>
  );
}

export default function BrandListScreen() {
  const controller = useBrandListController();
  return controller.loading ? <LoadingView {...controller} /> : <BrandListView {...controller} />;
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40,
  },
  headerRight: { width: 40 },
  center: { flex: 1, justifyContent: 'center', alignItems: 'center' },
  emptyText: { marginTop: 12, fontSize: 14 },
  listContent: { padding: 12 },
  brandItem: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 16,
    marginBottom: 12,
    borderRadius: 12,
  },
  brandLogo: {
    width: 64,
    height: 64,
    borderRadius: 8,
    backgroundColor: '#f5f5f5',
  },
  brandInfo: {
    flex: 1,
    marginLeft: 16,
  },
  brandName: {
    fontSize: 16,
    fontWeight: '600',
    marginBottom: 4,
  },
  productCount: {
    fontSize: 13,
  },
  footer: {
    padding: 16,
    alignItems: 'center',
  },
});
