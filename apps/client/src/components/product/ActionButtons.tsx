import React, { useState, useEffect } from 'react';
import { View, Text, TouchableOpacity, StyleSheet, Alert } from 'react-native';
import { useTranslation } from 'react-i18next';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { router } from 'expo-router';
import { useAuth } from '@/contexts/AuthContext';
import { apiClient } from '@/lib/api';
import { assertSuccess } from '@/lib/api/errors';

interface ProductDetails {
  id?: number
  name?: string
  pic?: string
  imageUrl?: string
}

interface FlashInfo {
  flashPrice: number | string
}

interface ActionButtonsProps {
  productDetails: ProductDetails;
  flashInfo?: FlashInfo;
  onOpenSKU: (type: 'cart' | 'buy') => void;
}

type Translate = (key: string) => string;
type AppColors = typeof Colors.light;

interface ProductCollectionItem {
  id: number
  productId: number
  productName: string
  productPic: string
}

interface ApiResponse<T> {
  code: string
  message?: string
  data: T
}

async function fetchFavoriteState(productId: number | undefined, t: Translate, isCurrent: () => boolean) {
  if (!productId) return { isFav: false, failed: false }
  try {
    const response = await apiClient.get<ApiResponse<ProductCollectionItem[]>>('/mall-user-service/action/productCollection/list')
    assertSuccess(response, t('favorites.load_failed'))
    const isFav = response.data?.some(item => item.productId === productId)
    return { isFav: !!isFav, failed: false }
  } catch (error: unknown) {
    if (isCurrent()) {
      console.error('Failed to load product favorite state:', error)
      Alert.alert(t('favorites.load_failed_title'), t('favorites.load_failed'))
    }
    return { isFav: false, failed: true }
  }
}

async function removeFavoriteRequest(productDetails: ProductDetails, t: Translate, setIsFavorite: (value: boolean) => void) {
  const response = await apiClient.delete<ApiResponse<void>>('/mall-user-service/action/productCollection/delete', {
    params: { productId: productDetails.id },
  })
  assertSuccess(response, t('favorites.remove_failed'))
  setIsFavorite(false)
  Alert.alert(t('common.success'), t('favorites.remove_success'))
}

async function addFavoriteRequest(productDetails: ProductDetails, t: Translate, setIsFavorite: (value: boolean) => void) {
  const response = await apiClient.post<ApiResponse<void>>('/mall-user-service/action/productCollection/add', {
    productId: productDetails.id,
    productName: productDetails.name,
    productPic: productDetails.pic || productDetails.imageUrl || '',
  })
  assertSuccess(response, t('favorites.toggle_failed'))
  setIsFavorite(true)
  Alert.alert(t('common.success'), t('favorites.add_success'))
}

async function toggleFavoriteRequest(
  isFavorite: boolean,
  productDetails: ProductDetails,
  t: Translate,
  setIsFavorite: (value: boolean) => void,
) {
  try {
    if (isFavorite) {
      await removeFavoriteRequest(productDetails, t, setIsFavorite);
    } else {
      await addFavoriteRequest(productDetails, t, setIsFavorite);
    }
  } catch (error: unknown) {
    console.error('Failed to toggle product favorite:', error)
    Alert.alert(t('common.error'), t('favorites.toggle_failed'));
  }
}

function useProductFavoriteSync(
  productId: number | undefined,
  t: Translate,
  userId: number | null,
  authLoading: boolean,
  setIsFavorite: React.Dispatch<React.SetStateAction<boolean>>
) {
  useEffect(() => {
    let active = true
    if (authLoading) return () => { active = false }
    if (!userId) {
      setIsFavorite(false)
      return () => { active = false }
    }
    fetchFavoriteState(productId, t, () => active).then(result => {
      if (active && !result.failed) setIsFavorite(result.isFav)
    })
    return () => { active = false }
  }, [authLoading, productId, t, userId, setIsFavorite])
}

function useProductFavorite(productDetails: ProductDetails, t: Translate, userId: number | null, authLoading: boolean) {
  const [isFavorite, setIsFavorite] = useState(false)
  useProductFavoriteSync(productDetails.id, t, userId, authLoading, setIsFavorite)
  const handleToggleFavorite = () => {
    if (!userId) return router.push('/auth/login')
    return toggleFavoriteRequest(isFavorite, productDetails, t, setIsFavorite)
  }
  return { isFavorite, handleToggleFavorite }
}

function createServiceHandler(productId: number | undefined, t: Translate, userId: number | null) {
  return async () => {
    if (!userId) {
      router.push('/auth/login')
      return
    }
    try {
      const response = await apiClient.post<ApiResponse<{ sessionId?: string }>>('/cs/conversation/create', {
        channel: 'PRODUCT',
        productId,
        orderId: null,
      })
      assertSuccess(response, t('home.product.chat_failed'))
      if (response.data?.sessionId) router.push(`/cs/${response.data.sessionId}`)
    } catch (error: unknown) {
      console.error('Failed to create product conversation:', error)
      Alert.alert(t('common.tip'), t('home.product.chat_failed'))
    }
  }
}

function BottomIconButton({ name, label, color, onPress, accessibilityState }: {
  name: React.ComponentProps<typeof IconSymbol>['name'];
  label: string;
  color: string;
  onPress: () => void;
  accessibilityState?: { selected?: boolean; disabled?: boolean };
}) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={label} accessibilityState={accessibilityState} onPress={onPress} style={styles.bottomIconBtn}>
      <IconSymbol name={name} size={24} color={color} />
      <Text style={[styles.bottomIconText, { color }]}>{label}</Text>
    </TouchableOpacity>
  );
}

function BottomLeftBar({ themeColors, t, isFavorite, onToggleFavorite, onServicePress }: {
  themeColors: AppColors;
  t: Translate;
  isFavorite: boolean;
  onToggleFavorite: () => void;
  onServicePress: () => void;
}) {
  const baseColor = themeColors.fontColorBase;
  const favoriteColor = isFavorite ? themeColors.primary : baseColor;
  return (
    <View style={styles.bottomLeft}>
      <BottomIconButton name="house" label={t('common.tabs.home')} color={baseColor} onPress={() => router.replace('/(tabs)')} />
      <BottomIconButton name="cart" label={t('common.tabs.cart')} color={baseColor} onPress={() => router.replace('/(tabs)/cart')} />
      <BottomIconButton name="message" label={t('home.product.service_title')} color={baseColor} onPress={onServicePress} />
      <BottomIconButton name={isFavorite ? 'heart.fill' : 'heart'} label={t('profile.menu.favorite')} color={favoriteColor} onPress={onToggleFavorite} accessibilityState={{ selected: isFavorite }} />
    </View>
  );
}

function FlashBuyButton({ flashInfo, t, onPress }: { flashInfo: FlashInfo; t: Translate; onPress: () => void }) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={t('home.product.flash_buy')}
      style={[styles.actionBtn, styles.flashBuyBtn]}
      onPress={onPress}
    >
      <Text style={styles.actionBtnFlashPrice}>￥{flashInfo.flashPrice}</Text>
      <Text style={styles.actionBtnText}>{t('home.product.flash_buy')}</Text>
    </TouchableOpacity>
  );
}

interface ProductActionButtonProps {
  label: string
  style: React.ComponentProps<typeof TouchableOpacity>['style']
  onPress: () => void
}

function ProductActionButton({ label, style, onPress }: ProductActionButtonProps) {
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={label} style={style} onPress={onPress}>
      <Text style={styles.actionBtnText}>{label}</Text>
    </TouchableOpacity>
  )
}

interface NormalActionButtonsProps {
  themeColors: AppColors
  t: Translate
  onOpenSKU: (type: 'cart' | 'buy') => void
}

function NormalActionButtons({ themeColors, t, onOpenSKU }: NormalActionButtonsProps) {
  return (
    <>
      <ProductActionButton label={t('home.product.add_to_cart')} style={[styles.actionBtn, styles.cartBtn]} onPress={() => onOpenSKU('cart')} />
      <ProductActionButton label={t('home.product.buy_now')} style={[styles.actionBtn, styles.buyBtn, { backgroundColor: themeColors.primary }]} onPress={() => onOpenSKU('buy')} />
    </>
  )
}

function BottomRightBar({ themeColors, t, flashInfo, onOpenSKU }: {
  themeColors: AppColors;
  t: Translate;
  flashInfo?: FlashInfo;
  onOpenSKU: (type: 'cart' | 'buy') => void;
}) {
  if (flashInfo) return <FlashBuyButton flashInfo={flashInfo} t={t} onPress={() => onOpenSKU('buy')} />;
  return <NormalActionButtons themeColors={themeColors} t={t} onOpenSKU={onOpenSKU} />;
}

function ActionButtonsView({ themeColors, t, isFavorite, flashInfo, onToggleFavorite, onServicePress, onOpenSKU }: {
  themeColors: AppColors;
  t: Translate;
  isFavorite: boolean;
  flashInfo?: FlashInfo;
  onToggleFavorite: () => void;
  onServicePress: () => void;
  onOpenSKU: (type: 'cart' | 'buy') => void;
}) {
  return (
    <View style={[styles.bottomBar, { backgroundColor: themeColors.background }]}>
      <BottomLeftBar themeColors={themeColors} t={t} isFavorite={isFavorite} onToggleFavorite={onToggleFavorite} onServicePress={onServicePress} />
      <BottomRightBar themeColors={themeColors} t={t} flashInfo={flashInfo} onOpenSKU={onOpenSKU} />
    </View>
  );
}

export function ActionButtons({ productDetails, flashInfo, onOpenSKU }: ActionButtonsProps) {
  const { t } = useTranslation()
  const { userId, isLoading: authLoading } = useAuth()
  const { isFavorite, handleToggleFavorite } = useProductFavorite(productDetails, t, userId, authLoading)
  const colorScheme = useColorScheme() ?? 'light'
  const themeColors = Colors[colorScheme]
  const handleServicePress = createServiceHandler(productDetails?.id, t, userId)
  return (
    <ActionButtonsView
      themeColors={themeColors}
      t={t}
      isFavorite={isFavorite}
      flashInfo={flashInfo}
      onToggleFavorite={handleToggleFavorite}
      onServicePress={handleServicePress}
      onOpenSKU={onOpenSKU}
    />
  );
}

const styles = StyleSheet.create({
  bottomBar: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    height: 80,
    flexDirection: 'row',
    paddingHorizontal: 15,
    paddingTop: 10,
    paddingBottom: 25,
    borderTopWidth: 1,
    borderTopColor: '#f0f0f0',
  },
  bottomLeft: {
    flexDirection: 'row',
    flex: 1,
    justifyContent: 'space-around',
    alignItems: 'center',
  },
  bottomIconBtn: {
    alignItems: 'center',
  },
  bottomIconText: {
    fontSize: 10,
    marginTop: 4,
  },
  bottomRight: {
    flex: 2,
    flexDirection: 'row',
    alignItems: 'center',
    marginLeft: 10,
  },
  actionBtn: {
    flex: 1,
    height: 44,
    justifyContent: 'center',
    alignItems: 'center',
  },
  cartBtn: {
    backgroundColor: '#ff9500',
    borderTopLeftRadius: 22,
    borderBottomLeftRadius: 22,
  },
  buyBtn: {
    borderTopRightRadius: 22,
    borderBottomRightRadius: 22,
  },
  flashBuyBtn: {
    flex: 1,
    height: 44,
    justifyContent: 'center',
    alignItems: 'center',
    borderRadius: 22,
    backgroundColor: '#ff2d2d',
    flexDirection: 'row',
    gap: 4,
  },
  actionBtnFlashPrice: {
    color: '#fff',
    fontSize: 12,
    textDecorationLine: 'line-through',
    opacity: 0.8,
  },
  actionBtnText: {
    color: '#fff',
    fontSize: 14,
    fontWeight: 'bold',
  },
});
