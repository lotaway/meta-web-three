import React, { useState, useEffect } from 'react';
import { useTranslation } from 'react-i18next';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  Image,
  useWindowDimensions,
  Alert,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { useLocalSearchParams, router, Stack } from 'expo-router';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { useCart } from '@/hooks/useCart';
import { API_BASE_URL } from '@/api/generated';
import { ProductDetailContainer } from '@/containers/product/ProductDetailContainer';
import type { ProductDetailVM } from '@/adapters/productAdapter';
import { recommendationHooks } from '@/lib/api/graphql-hooks';
import { useAuth } from '@/contexts/AuthContext';
import RenderHTML from 'react-native-render-html';
import { SkuSelector, type SpecGroup, type SKUInfo } from '@/components/product/SkuSelector';
import { ProductInfo } from '@/components/product/ProductInfo';
import { CommentPreview } from '@/components/product/CommentPreview';
import { RelatedProducts } from '@/components/product/RelatedProducts';
import { ActionButtons } from '@/components/product/ActionButtons';

type RouteId = string | string[] | undefined;
type Translate = ReturnType<typeof useTranslation>['t'];
type AppColors = typeof Colors.light;
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>;
interface FlashInfo {
  inFlash: true;
  sessionId: string;
  flashPrice: number | string;
}
type SetFlashInfo = React.Dispatch<React.SetStateAction<FlashInfo | null>>;
type SKUConfirmHandler = (
  selectedSpecs: Record<string, string>,
  sku: SKUInfo | null,
  quantity: number,
  closeOnly: boolean,
  productSkuId: number
) => void | Promise<void>;
type SkuActionType = 'cart' | 'buy';

function getProductImages(productDetails: ProductDetailVM) {
  if (!productDetails) return [];
  const albumPics = productDetails.albumPics ? productDetails.albumPics.split(',') : [];
  return [productDetails.pic, ...albumPics].filter(Boolean);
}

function isFlashInfo(value: unknown): value is FlashInfo {
  if (typeof value !== 'object' || value === null) return false
  if (!('inFlash' in value) || !('sessionId' in value) || !('flashPrice' in value)) return false
  return value.inFlash === true && typeof value.sessionId === 'string' && (typeof value.flashPrice === 'number' || typeof value.flashPrice === 'string')
}

function recordProductBehavior(userId: string, productId: string, action: 'VIEW' | 'CART') {
  void recommendationHooks.recordBehavior(userId, productId, action).catch(error => {
    console.warn('Failed to record product behavior', error)
  })
}

async function loadFlashInfo(id: RouteId): Promise<FlashInfo | null> {
  const productId = Array.isArray(id) ? id[0] : id
  if (!productId) return null
  try {
    const response = await fetch(`${API_BASE_URL}/mall-trade-service/flash/product/${productId}`)
    if (!response.ok) return null
    const payload: unknown = await response.json()
    if (typeof payload !== 'object' || payload === null || !('data' in payload)) return null
    return isFlashInfo(payload.data) ? payload.data : null
  } catch (error) {
    console.warn('Failed to load flash promotion info', error)
    return null
  }
}

function getSelectedProductSkuId(args: SkuConfirmArgs) {
  return args.sku ? Number(args.sku.skuId) : args.productSkuId
}

function reportAddToCartFailure(error: unknown, t: Translate) {
  const message = error instanceof Error ? error.message : t('common.error')
  Alert.alert(t('common.error'), message)
}

async function addSelectedSkuToCart(args: SkuConfirmArgs): Promise<void> {
  if (!args.userId) return router.push('/auth/login')
  const productSkuId = getSelectedProductSkuId(args)
  if (!productSkuId) return Alert.alert(args.t('common.error'), args.t('home.product.add_to_cart_failed'))
  try {
    const cartItemId = await args.addItem({ productId: Number(args.id), quantity: args.quantity, productSkuId })
    if (cartItemId <= 0) throw new Error(args.t('home.product.add_to_cart_failed'))
    recordProductBehavior(args.userId, String(args.id), 'CART')
    Alert.alert(args.t('common.success'), args.t('home.product.added_to_cart'))
  } catch (error: unknown) {
    reportAddToCartFailure(error, args.t)
  }
}

function openFlashCheckout(args: SkuConfirmArgs & { flashInfo: FlashInfo }) {
  router.push({
    pathname: '/flash/checkout',
    params: {
      sessionId: args.flashInfo.sessionId, productId: args.id,
      skuId: args.sku?.skuId ?? args.productSkuId, productName: '', productPic: '',
      quantity: args.quantity, flashPrice: args.flashInfo.flashPrice,
    },
  });
}

function openNormalCheckout(args: SkuConfirmArgs) {
  router.push({ pathname: '/checkout', params: { productId: args.id, quantity: args.quantity, skuId: args.sku?.skuId ?? args.productSkuId } });
}

function confirmSkuSelection(args: SkuConfirmArgs) {
  args.setSkuSelectorVisible(false);
  if (args.closeOnly) return;
  if (args.skuActionType === 'cart') return addSelectedSkuToCart(args);
  if (args.skuActionType === 'buy' && args.flashInfo) return openFlashCheckout(args);
  openNormalCheckout(args);
}

function ProductBanner({ images, productName, t }: { images: string[]; productName: string; t: Translate }) {
  const { width } = useWindowDimensions();
  return (
    <ScrollView horizontal pagingEnabled showsHorizontalScrollIndicator={false} style={{ height: width }}>
      {images.map((uri, index) => (
        <Image key={index} accessible accessibilityLabel={t("product.image_alt", { name: productName })} source={{ uri }} style={[styles.bannerImage, { width, height: width }]} />
      ))}
    </ScrollView>
  );
}

function ProductDetailHTML({ contentWidth, html, colors, t }: { contentWidth: number; html: string; colors: AppColors; t: Translate }) {
  return (
    <View style={[styles.detailDesc, { backgroundColor: colors.card }]}>
      <View style={styles.detailHeader}>
        <View style={[styles.headerLine, { backgroundColor: colors.border }]} />
        <Text style={[styles.headerText, { color: colors.fontColorDark }]}>{t('home.product.graph_detail')}</Text>
        <View style={styles.headerLine} />
      </View>
      <View style={styles.htmlWrapper}>
        <RenderHTML
          contentWidth={contentWidth - 20}
          source={{ html: html || `<p>${t('home.product.no_detail')}</p>` }}
          tagsStyles={{ img: { width: '100%', height: 'auto' }, p: { color: colors.fontColorDark } }}
        />
      </View>
    </View>
  );
}

function LoadingView({ t }: { t: Translate }) {
  return (
    <View style={[styles.container, styles.center]}>
      <Text>{t('common.loading')}</Text>
    </View>
  );
}

function ProductDetailBody({ productDetails, colors, t, contentWidth, productImages, onOpenSKU }: {
  productDetails: ProductDetailVM
  colors: AppColors
  t: Translate
  contentWidth: number
  productImages: string[]
  onOpenSKU: (type: SkuActionType) => void
}) {
  return (
    <ScrollView showsVerticalScrollIndicator={false}>
      <ProductBanner images={productImages} productName={productDetails.name} t={t} />
      <ProductInfo productDetails={productDetails} onOpenSKU={onOpenSKU} />
      <CommentPreview productId={productDetails.id} productName={productDetails.name} colors={colors} />
      <ProductDetailHTML contentWidth={contentWidth} html={productDetails.detailMobileHtml} colors={colors} t={t} />
      <RelatedProducts />
      <View style={styles.footerSpacer} />
    </ScrollView>
  );
}

interface ProductDetailFooterProps {
  productDetails: ProductDetailVM
  flashInfo: FlashInfo | null
  onOpenSKU: (type: SkuActionType) => void
  skuSelectorVisible: boolean
  skuActionType: SkuActionType
  productImages: string[]
  specs: SpecGroup[]
  skus: SKUInfo[]
  onSKUConfirm: SKUConfirmHandler
}

function ProductDetailFooter({ productDetails, flashInfo, onOpenSKU, skuSelectorVisible, skuActionType, productImages, specs, skus, onSKUConfirm }: ProductDetailFooterProps) {
  return (
    <>
      <ActionButtons productDetails={productDetails} flashInfo={flashInfo} onOpenSKU={onOpenSKU} />
      <SkuSelector visible={skuSelectorVisible} productImage={productImages[0]} productName={productDetails.name}
        productPrice={String(productDetails.price)} productOriginalPrice={String(productDetails.originalPrice)}
        specs={specs} skus={skus}
        onClose={() => onSKUConfirm({}, null, 0, true, productDetails.skuId)}
        onConfirm={(selectedSpecs, sku, quantity) => onSKUConfirm(selectedSpecs, sku, quantity, false, productDetails.skuId)}
        actionType={skuActionType}
      />
    </>
  )
}

function useProductDetailState() {
  const colorScheme = useColorScheme() ?? 'light';
  const colors = Colors[colorScheme];
  const { width: contentWidth } = useWindowDimensions();
  const { addItem } = useCart();
  const { userId } = useAuth();
  const [skuSelectorVisible, setSkuSelectorVisible] = useState(false);
  const [skuActionType, setSkuActionType] = useState<SkuActionType>('cart');
  const [flashInfo, setFlashInfo] = useState<FlashInfo | null>(null);
  return { colors, contentWidth, addItem, userId, skuSelectorVisible, setSkuSelectorVisible, skuActionType, setSkuActionType, flashInfo, setFlashInfo };
}

type ProductDetailState = ReturnType<typeof useProductDetailState>;

function useProductDetailEffects(id: RouteId, userId: ProductDetailState['userId'], setFlashInfo: SetFlashInfo) {
  useEffect(() => {
    if (userId && id) recordProductBehavior(userId, String(id), 'VIEW');
  }, [userId, id]);
  useEffect(() => {
    let active = true
    setFlashInfo(null)
    loadFlashInfo(id).then(result => {
      if (active) setFlashInfo(result)
    })
    return () => {
      active = false
    }
  }, [id]);
}

interface SkuConfirmArgs {
  t: Translate;
  id: RouteId;
  productSkuId: number;
  sku: SKUInfo | null;
  quantity: number;
  closeOnly: boolean;
  skuActionType: SkuActionType;
  flashInfo: FlashInfo | null;
  userId: ProductDetailState['userId'];
  addItem: ProductDetailState['addItem'];
  setSkuSelectorVisible: SetBoolean;
}

function createProductDetailHandlers(t: Translate, id: RouteId, state: ProductDetailState) {
  return {
    handleOpenSKU: (actionType: SkuActionType) => {
      state.setSkuActionType(actionType);
      state.setSkuSelectorVisible(true);
    },
    handleSKUConfirm: (selectedSpecs: Record<string, string>, sku: SKUInfo | null, quantity: number, closeOnly: boolean, productSkuId: number) =>
      confirmSkuSelection({ t, id, productSkuId, sku, quantity, closeOnly, ...state }),
  };
}

function useProductDetailLogic(t: Translate, id: RouteId) {
  const state = useProductDetailState();
  useProductDetailEffects(id, state.userId, state.setFlashInfo);
  return { ...state, ...createProductDetailHandlers(t, id, state) };
}

type ProductDetailLogic = ReturnType<typeof useProductDetailLogic>;

interface ProductDetailContentProps extends ProductDetailLogic {
  t: Translate;
  productDetails: ProductDetailVM | null;
  isPageLoading: boolean;
  loadError: 'not-found' | 'load-failed' | null;
}

function ProductDetailReadyView(props: Omit<ProductDetailContentProps, 'productDetails'> & { productDetails: ProductDetailVM }) {
  const { colors, t, contentWidth, productDetails, flashInfo, skuSelectorVisible, skuActionType, handleOpenSKU, handleSKUConfirm } = props;
  const productImages = getProductImages(productDetails);
  const specs: SpecGroup[] = []
  const skus: SKUInfo[] = []
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <Stack.Screen options={{ title: t('home.product.detail_title'), headerTransparent: true, headerTitle: '' }} />
      <ProductDetailBody productDetails={productDetails} colors={colors} t={t} contentWidth={contentWidth} productImages={productImages} onOpenSKU={handleOpenSKU} />
      <ProductDetailFooter productDetails={productDetails} flashInfo={flashInfo} onOpenSKU={handleOpenSKU} skuSelectorVisible={skuSelectorVisible} skuActionType={skuActionType} productImages={productImages} specs={specs} skus={skus} onSKUConfirm={handleSKUConfirm} />
    </SafeAreaView>
  );
}

function ProductDetailUnavailableView({ t, loadError }: Pick<ProductDetailContentProps, 't' | 'loadError'>) {
  return (
    <View style={[styles.container, styles.center]}>
      <Text>{t(loadError === 'load-failed' ? 'product.load_failed' : 'product.not_found')}</Text>
    </View>
  )
}

function ProductDetailContent(props: ProductDetailContentProps) {
  const { t, productDetails, isPageLoading, loadError } = props;
  if (isPageLoading) return <LoadingView t={t} />;
  if (!productDetails) return <ProductDetailUnavailableView t={t} loadError={loadError} />
  return <ProductDetailReadyView {...props} productDetails={productDetails} />;
}

function parseProductId(value: string | string[] | undefined): number | null {
  const raw = Array.isArray(value) ? value.length === 1 ? value[0] : undefined : value
  const id = Number(raw)
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

export default function ProductDetailScreen() {
  const { t } = useTranslation();
  const { id } = useLocalSearchParams<{ id?: string | string[] }>();
  const logic = useProductDetailLogic(t, id);
  return (
    <ProductDetailContainer productId={parseProductId(id)}>
      {(content) => <ProductDetailContent {...logic} t={t} {...content} />}
    </ProductDetailContainer>
  );
}

const styles = StyleSheet.create({
  container: { flex:1 },
  center: { justifyContent: 'center', alignItems: 'center' },
  bannerImage: { resizeMode: 'cover' },
  detailDesc: { marginTop: 15, paddingBottom: 20 },
  detailHeader: { flexDirection: 'row', alignItems: 'center', justifyContent: 'center', paddingVertical: 20 },
  headerLine: { width: 50, height: 1, marginHorizontal: 15 },
  headerText: { fontSize: 16, fontWeight: '600' },
  htmlWrapper: { paddingHorizontal: 10 },
  footerSpacer: { height: 100 },
});
