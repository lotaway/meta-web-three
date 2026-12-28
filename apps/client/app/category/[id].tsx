import React, { useState, useCallback, useRef } from 'react';
import {
  View,
  Text,
  StyleSheet,
  FlatList,
  TouchableOpacity,
  Image,
  ActivityIndicator,
  useWindowDimensions,
  Alert,
} from 'react-native';
import { useLocalSearchParams, router } from 'expo-router';
import { useTranslation } from 'react-i18next';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { productApi, categoryApi } from '@/api/generated';
import type { ProductDTO } from '@/src/generated/api/models'
import { withRequiredIds, type WithRequiredId } from '@/adapters/requiredId'
import type { CategoryVM } from '@/containers/category/CategoryContainer';

type SortType = 'comprehensive' | 'sales' | 'price-asc' | 'price-desc';
type RouteId = string | string[] | undefined;
type AppColors = typeof Colors.light;
type AppRouter = typeof router;
type Translate = ReturnType<typeof useTranslation>['t'];
type ProductDTOWithId = WithRequiredId<ProductDTO>;
type SetProducts = React.Dispatch<React.SetStateAction<ProductDTOWithId[]>>;
type SetCateList = React.Dispatch<React.SetStateAction<CategoryVM[]>>;
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>;
type SetSortType = React.Dispatch<React.SetStateAction<SortType>>;
type SetNumberOrNull = React.Dispatch<React.SetStateAction<number | null>>;
type PageRef = React.MutableRefObject<number>;

const SORT_PARAM_BY_TYPE: Record<SortType, number> = {
  comprehensive: 0,
  sales: 1,
  'price-asc': 2,
  'price-desc': 3,
};

function getSortParam(sortType: SortType) {
  return SORT_PARAM_BY_TYPE[sortType];
}

function parseCategoryId(id: RouteId): number | null {
  const raw = Array.isArray(id) ? id[0] : id
  const value = Number(raw)
  return Number.isSafeInteger(value) && value > 0 ? value : null
}

async function loadCategoryListData(
  id: RouteId,
  t: Translate,
  setCateList: SetCateList,
  isCurrent: () => boolean
) {
  try {
    const categoryId = parseCategoryId(id)
    const parentId = categoryId ? Math.floor(categoryId / 100) * 100 : 0
    const response = await categoryApi.viewChildren({ parentId })
    if (isCurrent()) {
      setCateList(withRequiredIds(response.data).map(item => ({
        id: item.id,
        name: item.name ?? '',
        icon: item.icon ?? undefined,
        parentId: item.parentId ?? 0
      })))
    }
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Load category list failed:', error)
    Alert.alert(t('common.error'), t('category.load_failed'))
  }
}

async function fetchProductsData(
  selectedCateId: number | null,
  sortType: SortType,
  pageNum: number,
  pageSize: number
): Promise<ProductDTOWithId[] | null> {
  const response = await productApi.searchProducts({
    categoryId: selectedCateId ?? undefined,
    sort: getSortParam(sortType),
    pageNum,
    pageSize
  })
  return Array.isArray(response.data) ? withRequiredIds(response.data) : null
}

function updateProductListState(
  newProducts: ProductDTOWithId[],
  isRefresh: boolean,
  setProducts: SetProducts,
  setHasMore: SetBoolean,
  hasMoreRef: React.MutableRefObject<boolean>,
  pageNumRef: PageRef,
  pageSize: number
) {
  if (isRefresh) setProducts(newProducts)
  else setProducts(prev => [...prev, ...newProducts])
  const hasMore = newProducts.length >= pageSize
  hasMoreRef.current = hasMore
  setHasMore(hasMore)
  pageNumRef.current += 1
}

interface LoadProductDeps {
  loadingRef: React.MutableRefObject<boolean>
  loadingMoreRef: React.MutableRefObject<boolean>
  hasMoreRef: React.MutableRefObject<boolean>
  requestIdRef: React.MutableRefObject<number>
  setLoading: SetBoolean
  setLoadingMore: SetBoolean
  pageNumRef: PageRef
  fetchProducts: (pageNum: number) => Promise<ProductDTOWithId[] | null>
  updateProductState: (products: ProductDTOWithId[], refresh: boolean) => void
  t: Translate
}

async function loadProductList(isRefresh: boolean, deps: LoadProductDeps) {
  if (!isRefresh && (deps.loadingRef.current || deps.loadingMoreRef.current || !deps.hasMoreRef.current)) return
  const requestId = ++deps.requestIdRef.current
  if (isRefresh) {
    deps.loadingRef.current = true
    deps.loadingMoreRef.current = false
    deps.setLoading(true)
    deps.setLoadingMore(false)
    deps.pageNumRef.current = 1
  } else {
    deps.loadingMoreRef.current = true
    deps.setLoadingMore(true)
  }
  try {
    const products = await deps.fetchProducts(deps.pageNumRef.current)
    if (requestId === deps.requestIdRef.current && products) {
      deps.updateProductState(products, isRefresh)
    }
  } catch (error: unknown) {
    if (requestId !== deps.requestIdRef.current) return
    console.error('Load products failed:', error)
    Alert.alert(deps.t('common.error'), deps.t('category.products_load_failed'))
  } finally {
    if (requestId === deps.requestIdRef.current) {
      deps.loadingRef.current = false
      deps.loadingMoreRef.current = false
      deps.setLoading(false)
      deps.setLoadingMore(false)
    }
  }
}

function openProduct(productId: number, appRouter: AppRouter) {
  appRouter.push({ pathname: '/product/[id]', params: { id: productId } });
}

function useCategoryListState() {
  const { id } = useLocalSearchParams<{ id?: string | string[] }>()
  const [products, setProducts] = useState<ProductDTOWithId[]>([])
  const [cateList, setCateList] = useState<CategoryVM[]>([])
  const [loading, setLoading] = useState(false)
  const [loadingMore, setLoadingMore] = useState(false)
  const [hasMore, setHasMore] = useState(true)
  const [sortType, setSortType] = useState<SortType>('comprehensive')
  const [priceOrder, setPriceOrder] = useState<'asc' | 'desc'>('asc')
  const [cateMaskVisible, setCateMaskVisible] = useState(false)
  const [selectedCateId, setSelectedCateId] = useState<number | null>(() => parseCategoryId(id))
  const pageNumRef = useRef(1)
  const pageSize = 10
  const loadingRef = useRef(false)
  const loadingMoreRef = useRef(false)
  const hasMoreRef = useRef(true)
  const requestIdRef = useRef(0)
  const categoryRequestIdRef = useRef(0)
  return {
    id,
    products,
    setProducts,
    cateList,
    setCateList,
    loading,
    setLoading,
    loadingMore,
    setLoadingMore,
    hasMore,
    setHasMore,
    sortType,
    setSortType,
    priceOrder,
    setPriceOrder,
    cateMaskVisible,
    setCateMaskVisible,
    selectedCateId,
    setSelectedCateId,
    pageNumRef,
    pageSize,
    loadingRef,
    loadingMoreRef,
    hasMoreRef,
    requestIdRef,
    categoryRequestIdRef
  }
}

type CategoryState = ReturnType<typeof useCategoryListState>

function useCategoryListActions(state: CategoryState) {
  const { t } = useTranslation()
  const loadCateList = useCallback(async () => {
    const requestId = ++state.categoryRequestIdRef.current
    await loadCategoryListData(
      state.id,
      t,
      state.setCateList,
      () => requestId === state.categoryRequestIdRef.current
    )
  }, [state.id, state.setCateList, state.categoryRequestIdRef, t])
  const loadProducts = useCallback((isRefresh = false) => loadProductList(isRefresh, {
    loadingRef: state.loadingRef,
    loadingMoreRef: state.loadingMoreRef,
    hasMoreRef: state.hasMoreRef,
    requestIdRef: state.requestIdRef,
    setLoading: state.setLoading,
    setLoadingMore: state.setLoadingMore,
    pageNumRef: state.pageNumRef,
    fetchProducts: pageNum => fetchProductsData(
      state.selectedCateId,
      state.sortType,
      pageNum,
      state.pageSize
    ),
    updateProductState: (products, refresh) => updateProductListState(
      products,
      refresh,
      state.setProducts,
      state.setHasMore,
      state.hasMoreRef,
      state.pageNumRef,
      state.pageSize
    ),
    t
  }), [
    state.selectedCateId,
    state.sortType,
    state.loadingRef,
    state.loadingMoreRef,
    state.hasMoreRef,
    state.requestIdRef,
    state.setLoading,
    state.setLoadingMore,
    state.pageNumRef,
    state.pageSize,
    state.setProducts,
    state.setHasMore,
    t
  ])
  React.useEffect(() => {
    void loadCateList()
    return () => {
      state.categoryRequestIdRef.current += 1
    }
  }, [loadCateList, state.categoryRequestIdRef])
  React.useEffect(() => {
    void loadProducts(true)
    return () => {
      state.requestIdRef.current += 1
    }
  }, [loadProducts, state.requestIdRef])
  return { loadCateList, loadProducts }
}

type CategoryActions = ReturnType<typeof useCategoryListActions>

function createCategoryHandlers(state: CategoryState, actions: CategoryActions) {
  return {
    handleCateChange: (cateId: number) => {
      state.setSelectedCateId(cateId)
      state.setCateMaskVisible(false)
      state.setProducts([])
      state.pageNumRef.current = 1
      state.hasMoreRef.current = true
    },
    handleSortChange: (type: SortType) => {
      const nextSortType = resolveNextSortType(type, state.sortType)
      state.setSortType(nextSortType)
      state.setProducts([])
      state.pageNumRef.current = 1
      state.hasMoreRef.current = true
    },
    handleProductPress: (productId: number) => openProduct(productId, router)
  }
}

type CategoryHandlers = ReturnType<typeof createCategoryHandlers>

function useCategoryListController() {
  const { t } = useTranslation()
  const colorScheme = useColorScheme() ?? 'light'
  const colors = Colors[colorScheme]
  const state = useCategoryListState()
  const actions = useCategoryListActions(state)
  return { t, colors, ...state, ...actions, ...createCategoryHandlers(state, actions) }
}

interface CategoryListViewProps extends CategoryState, CategoryActions, CategoryHandlers {
  t: Translate;
  colors: AppColors;
}

function ProductItem({ item, colors, handleProductPress }: Pick<CategoryListViewProps, 'colors' | 'handleProductPress'> & { item: ProductDTOWithId }) {
  const { width } = useWindowDimensions();
  const cardWidth = (width - 36) / 2;
  return (
    <TouchableOpacity
      style={[styles.productItem, { width: cardWidth, backgroundColor: colors.card }]}
      onPress={() => handleProductPress(item.id)}
      accessibilityRole="button"
      accessibilityLabel={item.name}
    >
      <Image source={{ uri: item.imageUrl || 'https://via.placeholder.com/150' }} style={[styles.productImage, { height: cardWidth }]} resizeMode="cover" />
      <View style={styles.productInfo}>
        <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>{item.name}</Text>
        <View style={styles.priceRow}>
          <Text style={[styles.price, { color: colors.tint }]}>¥{item.price}</Text>
        </View>
      </View>
    </TouchableOpacity>
  );
}

function SortOption({ label, active, onPress }: { label: string; active: boolean; onPress: () => void }) {
  return (
    <TouchableOpacity
      style={styles.sortItem}
      onPress={onPress}
      accessibilityRole="button"
      accessibilityLabel={label}
      accessibilityState={{ selected: active }}
    >
      <Text style={[styles.sortText, active && styles.sortTextActive]}>{label}</Text>
    </TouchableOpacity>
  );
}

function PriceSortOption({ colors, sortType, handleSortChange, t }: Pick<CategoryListViewProps, 'colors' | 'sortType' | 'handleSortChange' | 't'>) {
  const priceActive = sortType === 'price-asc' || sortType === 'price-desc';
  return (
    <TouchableOpacity
      style={styles.sortItem}
      onPress={() => handleSortChange('price-asc')}
      accessibilityRole="button"
      accessibilityLabel={t('category.sort_price')}
      accessibilityState={{ selected: priceActive }}
    >
      <Text style={[styles.sortText, priceActive && styles.sortTextActive]}>
        {t('category.sort_price')}
      </Text>
      <View style={styles.priceOrderIcons}>
        <IconSymbol name="chevron.up" size={12} color={sortType === 'price-asc' ? colors.tint : colors.textSecondary} />
        <IconSymbol name="chevron.down" size={12} color={sortType === 'price-desc' ? colors.tint : colors.textSecondary} />
      </View>
    </TouchableOpacity>
  );
}

function SortBar({ colors, sortType, t, handleSortChange, setCateMaskVisible }: Pick<CategoryListViewProps, 'colors' | 'sortType' | 't' | 'handleSortChange' | 'setCateMaskVisible'>) {
  return (
    <View style={[styles.sortBar, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <SortOption label={t('category.sort_default')} active={sortType === 'comprehensive'} onPress={() => handleSortChange('comprehensive')} />
      <SortOption label={t('category.sort_sales')} active={sortType === 'sales'} onPress={() => handleSortChange('sales')} />
      <PriceSortOption colors={colors} sortType={sortType} handleSortChange={handleSortChange} t={t} />
      <TouchableOpacity style={styles.cateButton} onPress={() => setCateMaskVisible(true)} accessibilityRole="button" accessibilityLabel={t('category.filter')}>
        <IconSymbol name="line.3.horizontal.decrease.circle" size={20} color={colors.text} />
      </TouchableOpacity>
    </View>
  );
}

function CateItem({ item, selectedCateId, colors, handleCateChange }: Pick<CategoryListViewProps, 'selectedCateId' | 'colors' | 'handleCateChange'> & { item: CategoryVM }) {
  return (
    <TouchableOpacity
      style={[styles.cateItem, selectedCateId === item.id && styles.cateItemSelected]}
      onPress={() => handleCateChange(item.id)}
      accessibilityRole="button"
      accessibilityLabel={item.name}
      accessibilityState={{ selected: selectedCateId === item.id }}
    >
      <Text style={[styles.cateItemText, { color: selectedCateId === item.id ? colors.tint : colors.text }]}>
        {item.name}
      </Text>
    </TouchableOpacity>
  );
}

function CateMask({ cateMaskVisible, cateList, colors, selectedCateId, handleCateChange, setCateMaskVisible, t }: Pick<CategoryListViewProps, 'cateMaskVisible' | 'cateList' | 'colors' | 'selectedCateId' | 'handleCateChange' | 'setCateMaskVisible' | 't'>) {
  return (
    <View
      pointerEvents={cateMaskVisible ? 'auto' : 'none'}
      style={[styles.cateMask, { backgroundColor: 'rgba(0,0,0,0.4)' }, cateMaskVisible ? styles.cateMaskVisible : styles.cateMaskHidden]}
    >
      <TouchableOpacity style={styles.cateMaskOverlay} onPress={() => setCateMaskVisible(false)} accessibilityRole="button" accessibilityLabel={t('category.close_filter')} />
      <View style={[styles.catePanel, { backgroundColor: colors.background }]}>
        <FlatList
          data={cateList}
          keyExtractor={(item) => String(item.id)}
          renderItem={({ item }) => <CateItem item={item} selectedCateId={selectedCateId} colors={colors} handleCateChange={handleCateChange} />}
        />
      </View>
    </View>
  );
}

function ListFooter({ loadingMore, hasMore, products, colors, t }: Pick<CategoryListViewProps, 'loadingMore' | 'hasMore' | 'products' | 'colors' | 't'>) {
  if (loadingMore) return <View style={styles.footer}><ActivityIndicator size="small" color={colors.tint} /></View>;
  if (!hasMore && products.length > 0) return <View style={styles.footer}><Text style={{ color: colors.textSecondary }}>{t('common.no_more_data')}</Text></View>;
  return null;
}

function EmptyView({ loading, products, colors, t }: Pick<CategoryListViewProps, 'loading' | 'products' | 'colors' | 't'>) {
  if (loading || products.length > 0) return null;
  return <View style={styles.empty}><Text style={{ color: colors.textSecondary }}>{t('common.no_data')}</Text></View>;
}

function LoadingView({ colors }: Pick<CategoryListViewProps, 'colors'>) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <ActivityIndicator size="large" color={colors.tint} />
    </SafeAreaView>
  );
}

function CategoryListView(props: CategoryListViewProps) {
  const { colors, products, loadProducts, handleProductPress } = props;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <SortBar {...props} />
      <FlatList
        data={products} keyExtractor={(item) => String(item.id)}
        renderItem={({ item }) => <ProductItem item={item} colors={colors} handleProductPress={handleProductPress} />}
        numColumns={2} columnWrapperStyle={styles.productRow} contentContainerStyle={styles.productList}
        onEndReached={() => loadProducts(false)} onEndReachedThreshold={0.5}
        ListFooterComponent={<ListFooter {...props} />}
        ListEmptyComponent={<EmptyView {...props} />}
      />
      <CateMask {...props} />
    </SafeAreaView>
  );
}

export default function CategoryListScreen() {
  const controller = useCategoryListController();
  return controller.loading ? <LoadingView {...controller} /> : <CategoryListView {...controller} />;
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  sortBar: {
    flexDirection: 'row',
    alignItems: 'center',
    height: 44,
    borderBottomWidth: StyleSheet.hairlineWidth,
    paddingHorizontal: 12,
  },
  sortItem: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    height: '100%',
  },
  sortText: {
    fontSize: 14,
    color: '#666',
  },
  sortTextActive: {
    color: '#007AFF',
    fontWeight: '600',
  },
  priceOrderIcons: {
    marginLeft: 4,
  },
  cateButton: {
    padding: 8,
  },
  productList: {
    padding: 12,
  },
  productRow: {
    justifyContent: 'space-between',
  },
  productItem: {
    width: 169.5,
    marginBottom: 12,
    borderRadius: 8,
    overflow: 'hidden',
  },
  productImage: {
    width: '100%',
    height: 169.5,
  },
  productInfo: {
    padding: 8,
  },
  productName: {
    fontSize: 14,
    fontWeight: '500',
    marginBottom: 4,
  },
  productSubtitle: {
    fontSize: 12,
    marginBottom: 8,
  },
  priceRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  price: {
    fontSize: 16,
    fontWeight: 'bold',
  },
  sales: {
    fontSize: 12,
  },
  cateMask: {
    position: 'absolute',
    top: 0,
    left: 0,
    right: 0,
    bottom: 0,
    zIndex: 100,
  },
  cateMaskVisible: {
    display: 'flex',
  },
  cateMaskHidden: {
    display: 'none',
  },
  cateMaskOverlay: {
    flex: 1,
  },
  catePanel: {
    position: 'absolute',
    right: 0,
    top: 0,
    bottom: 0,
    width: 200,
    padding: 12,
    shadowColor: '#000',
    shadowOffset: { width: -2, height: 0 },
    shadowOpacity: 0.1,
    shadowRadius: 4,
    elevation: 5,
  },
  cateItem: {
    paddingVertical: 12,
    paddingHorizontal: 8,
    borderBottomWidth: StyleSheet.hairlineWidth,
    borderBottomColor: '#eee',
  },
  cateItemSelected: {
    backgroundColor: '#f0f0f0',
  },
  cateItemText: {
    fontSize: 14,
  },
  footer: {
    padding: 16,
    alignItems: 'center',
  },
  empty: {
    padding: 40,
    alignItems: 'center',
  },
});
