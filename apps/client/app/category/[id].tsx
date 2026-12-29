import {
  View,
  Text,
  FlatList,
  TouchableOpacity,
  Image,
  ActivityIndicator,
  useWindowDimensions
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { IconSymbol } from '@/components/ui/IconSymbol'
import type { CategoryVM } from '@/containers/category/CategoryContainer'
import { styles } from '@/containers/category/category.styles'
import { getProductColumns, useCategoryListController, type CategoryListController, type ProductDTOWithId, type SortType } from './[id].controller'

type CategoryListViewProps = CategoryListController
type AppColors = CategoryListController['colors']
type Translate = CategoryListController['t']

function ProductItem({ item, colors, handleProductPress }: Pick<CategoryListViewProps, 'colors' | 'handleProductPress'> & { item: ProductDTOWithId }) {
  const { width } = useWindowDimensions();
  const columns = getProductColumns(width)
  const cardWidth = (width - 24 - (columns - 1) * 12) / columns;
  return (
    <TouchableOpacity
      style={[styles.productItem, { width: cardWidth, backgroundColor: colors.card }]}
      onPress={() => handleProductPress(item.id)}
      accessibilityRole="button"
      accessibilityLabel={item.name}
    >
      <Image accessible={false} source={{ uri: item.imageUrl || 'https://via.placeholder.com/150' }} style={[styles.productImage, { height: cardWidth }]} resizeMode="cover" />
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
  const { width } = useWindowDimensions()
  return (
    <View
      pointerEvents={cateMaskVisible ? 'auto' : 'none'}
      style={[styles.cateMask, { backgroundColor: 'rgba(0,0,0,0.4)' }, cateMaskVisible ? styles.cateMaskVisible : styles.cateMaskHidden]}
    >
      <TouchableOpacity style={styles.cateMaskOverlay} onPress={() => setCateMaskVisible(false)} accessibilityRole="button" accessibilityLabel={t('category.close_filter')} />
      <View style={[styles.catePanel, { backgroundColor: colors.background, width: Math.min(280, width * 0.75) }]}>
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
  const { width } = useWindowDimensions()
  const columns = getProductColumns(width)
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <SortBar {...props} />
      <FlatList
        key={`category-products-${columns}`}
        data={products} keyExtractor={(item) => String(item.id)}
        renderItem={({ item }) => <ProductItem item={item} colors={colors} handleProductPress={handleProductPress} />}
        numColumns={columns} columnWrapperStyle={styles.productRow} contentContainerStyle={styles.productList}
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


