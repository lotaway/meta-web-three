import React, { useState, useEffect, useRef } from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  Image,
  ActivityIndicator,
  useWindowDimensions,
  Alert,
} from 'react-native';
import { useRouter, useLocalSearchParams } from 'expo-router';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useTranslation } from 'react-i18next';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { brandApi } from '@/api/generated';
import type { Brand } from '@/src/generated/api/models/Brand';
import type { ProductDTO } from '@/src/generated/api/models/ProductDTO';
import { withRequiredIds, type WithRequiredId } from '@/adapters/requiredId';

type AppColors = typeof Colors.light;
type Translate = ReturnType<typeof useTranslation>['t'];
type ProductDTOWithId = WithRequiredId<ProductDTO>;

function getBrandProductColumns(width: number) {
  if (width >= 900) return 4
  if (width >= 600) return 3
  return 2
}

async function loadBrandDetailData(brandId: number): Promise<{ brand: Brand | null; products: ProductDTOWithId[] }> {
  const [detailRes, productsRes] = await Promise.all([
    brandApi.details({ id: brandId }),
    brandApi.listProducts1({ id: brandId }),
  ]);
  if (!Array.isArray(productsRes.data)) throw new TypeError('Invalid brand products response')
  return {
    brand: detailRes.data ?? null,
    products: withRequiredIds(productsRes.data),
  };
}

type BrandDetailSetters = Pick<BrandDetailState, 'setBrand' | 'setProducts' | 'setLoading'>

async function loadBrandDetailFlow(
  brandId: number,
  setters: BrandDetailSetters,
  t: Translate,
  isCurrent: () => boolean
) {
  setters.setLoading(true)
  try {
    const data = await loadBrandDetailData(brandId)
    if (!isCurrent()) return
    setters.setBrand(data.brand)
    setters.setProducts(data.products)
  } catch (error: unknown) {
    if (!isCurrent()) return
    console.error('Failed to load brand detail:', error)
    Alert.alert(t('common.error'), t('brand.load_failed'))
  } finally {
    if (isCurrent()) setters.setLoading(false)
  }
}

function parseBrandId(value: string | string[] | undefined): number | null {
  const raw = Array.isArray(value) ? value[0] : value
  const id = Number(raw)
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

function useBrandDetailState() {
  const [brand, setBrand] = useState<Brand | null>(null);
  const [products, setProducts] = useState<ProductDTOWithId[]>([]);
  const [loading, setLoading] = useState(true);
  return { brand, setBrand, products, setProducts, loading, setLoading };
}

type BrandDetailState = ReturnType<typeof useBrandDetailState>;

function createBrandDetailLoadEffect(
  id: string | string[] | undefined,
  t: Translate,
  state: BrandDetailState,
  requestIdRef: React.MutableRefObject<number>
) {
  const requestId = ++requestIdRef.current
  const brandId = parseBrandId(id)
  state.setBrand(null)
  state.setProducts([])
  if (brandId === null) {
    state.setLoading(false)
    return () => { requestIdRef.current += 1 }
  }
  const setters = { setBrand: state.setBrand, setProducts: state.setProducts, setLoading: state.setLoading }
  void loadBrandDetailFlow(brandId, setters, t, () => requestId === requestIdRef.current)
  return () => { requestIdRef.current += 1 }
}

function useBrandDetailController() {
  const { t } = useTranslation();
  const router = useRouter();
  const { id } = useLocalSearchParams<{ id?: string | string[] }>();
  const colorScheme = useColorScheme() ?? 'light';
  const colors = Colors[colorScheme];
  const state = useBrandDetailState();
  const requestIdRef = useRef(0)
  useEffect(
    () => createBrandDetailLoadEffect(id, t, state, requestIdRef),
    [id, t, state.setBrand, state.setProducts, state.setLoading]
  );
  return {
    t, router, colors, ...state,
    handleBack: () => router.back(),
    navigateToProduct: (productId: number) => router.push({ pathname: '/product/[id]', params: { id: productId } }),
  };
}

interface BrandDetailViewProps extends BrandDetailState {
  t: Translate;
  colors: AppColors;
  brand: Brand;
  handleBack: () => void;
  navigateToProduct: (productId: number) => void;
}

function DetailHeader({ colors, handleBack, title }: { colors: AppColors; handleBack: () => void; title?: string }) {
  const { t } = useTranslation()
  return (
    <View style={[styles.header, { borderBottomColor: colors.border }]}>
      <TouchableOpacity style={styles.backBtn} onPress={handleBack} accessibilityRole="button" accessibilityLabel={t('auth.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{title}</Text>
      <View style={styles.headerRight} />
    </View>
  );
}

function LoadingView({ colors, handleBack }: { colors: AppColors; handleBack: () => void }) {
  const { t } = useTranslation()
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <View style={styles.header}>
        <TouchableOpacity accessibilityRole="button" style={styles.backBtn} onPress={handleBack} accessibilityLabel={t('auth.back')}>
          <IconSymbol name="chevron.left" size={24} color={colors.text} />
        </TouchableOpacity>
        <Text style={[styles.headerTitle, { color: colors.text }]}>{t('brand.title')}</Text>
        <View style={styles.headerRight} />
      </View>
      <View style={styles.center}>
        <ActivityIndicator size="large" color={colors.tint} />
      </View>
    </SafeAreaView>
  );
}

function BrandNotFound({ colors, handleBack }: { colors: AppColors; handleBack: () => void }) {
  const { t } = useTranslation()
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <View style={styles.header}>
        <TouchableOpacity accessibilityRole="button" style={styles.backBtn} onPress={handleBack} accessibilityLabel={t('auth.back')}>
          <IconSymbol name="chevron.left" size={24} color={colors.text} />
        </TouchableOpacity>
        <Text style={[styles.headerTitle, { color: colors.text }]}>{t('brand.title')}</Text>
        <View style={styles.headerRight} />
      </View>
      <View style={styles.center}>
        <Text style={{ color: colors.textSecondary }}>{t('brand.not_found')}</Text>
      </View>
    </SafeAreaView>
  );
}

function BrandBanner({ brand }: { brand: Brand }) {
  const { width } = useWindowDimensions();
  if (!brand.areaPicture) return null;
  return <Image source={{ uri: brand.areaPicture }} style={[styles.bannerImage, { width }]} resizeMode="cover" accessibilityLabel={brand.name} />;
}

function BrandInfoCard({ brand, colors, t }: { brand: Brand; colors: AppColors; t: Translate }) {
  return (
    <View style={[styles.brandInfo, { backgroundColor: colors.card }]}>
      <Image accessible={false} source={{ uri: brand.logo || 'https://via.placeholder.com/80' }} style={styles.brandLogo} resizeMode="contain" />
      <View style={styles.brandMeta}>
        <Text style={[styles.brandName, { color: colors.text }]}>{brand.name}</Text>
        {brand.firstLetter && (
          <Text style={[styles.brandLetter, { color: colors.textSecondary }]}>
            {t('brand.first_letter', { letter: brand.firstLetter })}
          </Text>
        )}
        <Text style={[styles.productCount, { color: colors.textSecondary }]}>
          {t('brand.product_count', { count: brand.productCount ?? 0 })}
        </Text>
      </View>
    </View>
  );
}

function BrandStorySection({ brand, colors, t }: { brand: Brand; colors: AppColors; t: Translate }) {
  if (!brand.story) return null;
  return (
    <>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>{t('brand.story')}</Text>
      <View style={[styles.storyCard, { backgroundColor: colors.card }]}>
        <Text style={[styles.storyText, { color: colors.textSecondary }]}>{brand.story}</Text>
      </View>
    </>
  );
}

function BrandProductCard({ product, colors, navigateToProduct, t }: { product: ProductDTOWithId; colors: AppColors; navigateToProduct: (id: number) => void; t: Translate }) {
  const { width } = useWindowDimensions();
  const columns = getBrandProductColumns(width);
  const cardWidth = (width - 16 - columns * 12) / columns;
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t("brand.product_accessibility", { name: product.name, price: product.price })} style={[styles.productCard, { width: cardWidth, backgroundColor: colors.card }]} onPress={() => navigateToProduct(product.id)} activeOpacity={0.7}>
      <Image accessible={false} source={{ uri: product.imageUrl || 'https://via.placeholder.com/200' }} style={[styles.productImage, { width: cardWidth, height: cardWidth }]} resizeMode="cover" />
      <Text style={[styles.productName, { color: colors.text }]} numberOfLines={2}>{product.name}</Text>
      <Text style={styles.productPrice}>¥{product.price}</Text>
    </TouchableOpacity>
  );
}

function RelatedProductsSection({ products, colors, navigateToProduct, t }: { products: ProductDTOWithId[]; colors: AppColors; navigateToProduct: (id: number) => void; t: Translate }) {
  if (products.length === 0) return null;
  return (
    <>
      <Text style={[styles.sectionTitle, { color: colors.text }]}>{t('brand.related_products')}</Text>
      <View style={styles.productGrid}>
        {products.map((product) => <BrandProductCard key={product.id} product={product} colors={colors} navigateToProduct={navigateToProduct} t={t} />)}
      </View>
    </>
  );
}

function BrandDetailView(props: BrandDetailViewProps) {
  const { colors, brand, products, t, handleBack, navigateToProduct } = props;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <DetailHeader colors={colors} handleBack={handleBack} title={brand.name} />
      <ScrollView showsVerticalScrollIndicator={false}>
        <BrandBanner brand={brand} />
        <BrandInfoCard brand={brand} colors={colors} t={t} />
        <BrandStorySection brand={brand} colors={colors} t={t} />
        <RelatedProductsSection products={products} colors={colors} navigateToProduct={navigateToProduct} t={t} />
        <View style={styles.bottomSpacer} />
      </ScrollView>
    </SafeAreaView>
  );
}

export default function BrandDetailScreen() {
  const controller = useBrandDetailController();
  if (controller.loading) return <LoadingView colors={controller.colors} handleBack={controller.handleBack} />;
  if (!controller.brand) return <BrandNotFound colors={controller.colors} handleBack={controller.handleBack} />;
  return <BrandDetailView {...controller} brand={controller.brand} />;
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
  bannerImage: {
    height: 200,
  },
  brandInfo: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 16,
    margin: 12,
    borderRadius: 12,
  },
  brandLogo: {
    width: 72,
    height: 72,
    borderRadius: 8,
    backgroundColor: '#f5f5f5',
  },
  brandMeta: {
    flex: 1,
    marginLeft: 16,
  },
  brandName: {
    fontSize: 18,
    fontWeight: '700',
    marginBottom: 4,
  },
  brandLetter: {
    fontSize: 13,
    marginBottom: 2,
  },
  productCount: {
    fontSize: 13,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600',
    paddingHorizontal: 16,
    paddingTop: 16,
    paddingBottom: 8,
  },
  storyCard: {
    marginHorizontal: 12,
    padding: 16,
    borderRadius: 12,
  },
  storyText: {
    fontSize: 14,
    lineHeight: 22,
  },
  productGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    paddingHorizontal: 8,
  },
  productCard: {
    marginHorizontal: 6,
    marginBottom: 12,
    borderRadius: 12,
    overflow: 'hidden',
  },
  productImage: {
  },
  productName: {
    fontSize: 13,
    padding: 8,
    lineHeight: 18,
  },
  productPrice: {
    fontSize: 16,
    fontWeight: '700',
    color: '#FF3B30',
    paddingHorizontal: 8,
    paddingBottom: 8,
  },
  bottomSpacer: {
    height: 40,
  },
});
