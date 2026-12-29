import React, { useEffect, useState, useMemo } from 'react';
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  Image,
  TouchableOpacity,
  Alert,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { router } from 'expo-router'
import { useTranslation } from 'react-i18next';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { useCart } from '@/hooks/useCart';

interface ShoppingCartItem {
  id: number;
  productName: string;
  productPic: string;
  price: number;
  quantity: number;
  checked: boolean;
  spDataStr: string;
}

interface CheckoutItemParam {
  id: number;
  productName: string;
  productPic: string;
  price: number;
  quantity: number;
}

type CartHook = ReturnType<typeof useCart>;
type CartItemFromHook = CartHook['items'][number];
type CartItemWithId = CartItemFromHook & { id: number };
type AppColors = typeof Colors.light;
type Translate = ReturnType<typeof useTranslation>['t'];
type SetChecked = React.Dispatch<React.SetStateAction<Set<number>>>;

function hasPersistedCartItemId(item: CartItemFromHook): item is CartItemWithId {
  return typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0
}

function toggleChecked(itemId: number, checkedItems: Set<number>, setCheckedItems: SetChecked) {
  const next = new Set(checkedItems);
  if (next.has(itemId)) next.delete(itemId);
  else next.add(itemId);
  setCheckedItems(next);
}

function toggleAllChecked(cartItems: CartItemFromHook[], checkedItems: Set<number>, setCheckedItems: SetChecked) {
  if (cartItems.length === 0) return;
  if (checkedItems.size === cartItems.length) {
    setCheckedItems(new Set());
  } else {
    setCheckedItems(new Set(cartItems.filter(hasPersistedCartItemId).map((item) => item.id)));
  }
}

async function removeCartItems(ids: number[], removeItems: CartHook['removeItems'], t: Translate) {
  try {
    await removeItems(ids)
  } catch (error: unknown) {
    console.error('Failed to remove cart items:', error)
    Alert.alert(t('common.error'), t('cart.remove_failed'))
  }
}

async function changeItemQuantity(id: number, delta: number, cartItems: CartItemFromHook[], updateQuantity: CartHook['updateQuantity'], removeItems: CartHook['removeItems'], t: Translate) {
  const item = cartItems.find((i) => i.id === id)
  if (!item) return
  const newQty = (item.quantity ?? 0) + delta
  try {
    if (newQty < 1) await removeCartItems([id], removeItems, t)
    else await updateQuantity(id, newQty)
  } catch (error: unknown) {
    console.error('Failed to update cart quantity:', error)
    Alert.alert(t('common.error'), t('cart.update_failed'))
  }
}

function buildShoppingCartItems(cartItems: CartItemFromHook[], checkedItems: Set<number>, t: Translate): ShoppingCartItem[] {
  return cartItems.filter(hasPersistedCartItemId).map((item) => ({
    id: item.id,
    productName: item.productName || t('cart.product_default_name'),
    productPic: item.productPic || '',
    price: Number(item.price || 0),
    quantity: item.quantity ?? 0,
    checked: checkedItems.has(item.id),
    spDataStr: item.productAttr || '',
  }));
}

function buildSelectedTotal(shoppingCartItems: ShoppingCartItem[]) {
  return shoppingCartItems
    .filter((item) => item.checked)
    .reduce((sum, item) => sum + item.price * item.quantity, 0)
    .toFixed(2);
}

function buildSelectedItems(shoppingCartItems: ShoppingCartItem[]): CheckoutItemParam[] {
  return shoppingCartItems
    .filter((item) => item.checked)
    .map((item) => ({
      id: item.id, productName: item.productName, productPic: item.productPic,
      price: item.price, quantity: item.quantity,
    }));
}

function useCartController() {
  const { t } = useTranslation()
  const colorScheme = useColorScheme() ?? 'light';
  const colors = Colors[colorScheme];
  const cart = useCart();
  useEffect(() => {
    cart.fetchCart();
  }, [cart.fetchCart]);
  const [checkedItems, setCheckedItems] = useState<Set<number>>(new Set());
  const shoppingCartItems = useMemo(() => buildShoppingCartItems(cart.items, checkedItems, t), [cart.items, checkedItems, t]);
  const selectedTotalPrice = useMemo(() => buildSelectedTotal(shoppingCartItems), [shoppingCartItems]);
  const isAllItemSelected = shoppingCartItems.length > 0 && shoppingCartItems.every((item) => item.checked);
  const selectedItems = useMemo(() => buildSelectedItems(shoppingCartItems), [shoppingCartItems]);
  return { colors, t, ...cart, cartItems: cart.items, checkedItems, setCheckedItems, shoppingCartItems, selectedTotalPrice, isAllItemSelected, selectedItems };
}

type CartController = ReturnType<typeof useCartController>;

function createCartHandlers(controller: CartController) {
  return {
    onToggleCheck: (id: number) => toggleChecked(id, controller.checkedItems, controller.setCheckedItems),
    onToggleAll: () => toggleAllChecked(controller.items, controller.checkedItems, controller.setCheckedItems),
    onUpdateQuantity: (id: number, delta: number) => changeItemQuantity(id, delta, controller.items, controller.updateQuantity, controller.removeItems, controller.t),
    onRemove: (ids: number[]) => removeCartItems(ids, controller.removeItems, controller.t),
  };
}

type CartHandlers = ReturnType<typeof createCartHandlers>;

interface CartViewProps extends CartController, CartHandlers {}

function LoadingView({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={[styles.container, styles.empty, { backgroundColor: colors.background }]}>
      <Text style={[styles.emptyText, { color: colors.fontColorDisabled }]}>{t('cart.loading')}</Text>
    </View>
  );
}

function EmptyCartView({ colors, t, onGoShopping }: { colors: AppColors; t: Translate; onGoShopping: () => void }) {
  return (
    <View style={[styles.container, styles.empty, { backgroundColor: colors.background }]}>
      <IconSymbol name="cart.fill" size={100} color={colors.fontColorDisabled} />
      <Text style={[styles.emptyText, { color: colors.fontColorDisabled }]}>{t('cart.empty')}</Text>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('cart.goShopping')} onPress={onGoShopping} style={[styles.emptyBtn, { backgroundColor: colors.primary }]}>
        <Text style={styles.emptyBtnText}>{t('cart.goShopping')}</Text>
      </TouchableOpacity>
    </View>
  );
}

function QuantityStepper({ item, colors, onUpdateQuantity, t }: { item: ShoppingCartItem; colors: AppColors; onUpdateQuantity: CartHandlers['onUpdateQuantity']; t: Translate }) {
  return (
    <View style={[styles.stepBox, { backgroundColor: colors.background }]}>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('cart.decreaseQuantity', { productName: item.productName })} onPress={() => onUpdateQuantity(item.id, -1)} style={styles.stepBtn}>
        <Text style={[styles.stepText, { color: colors.text }]}>-</Text>
      </TouchableOpacity>
      <Text style={[styles.stepVal, { color: colors.text }]}>{item.quantity}</Text>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('cart.increaseQuantity', { productName: item.productName })} onPress={() => onUpdateQuantity(item.id, 1)} style={styles.stepBtn}>
        <Text style={[styles.stepText, { color: colors.text }]}>+</Text>
      </TouchableOpacity>
    </View>
  );
}

function CartItemRow({ item, colors, onToggleCheck, onUpdateQuantity, onRemove, t }: Pick<CartViewProps, 'colors' | 'onToggleCheck' | 'onUpdateQuantity' | 'onRemove'> & { item: ShoppingCartItem; t: Translate }) {
  return (
    <View style={[styles.cartItem, { backgroundColor: colors.card }]}>
      <TouchableOpacity accessibilityRole="checkbox" accessibilityState={{ checked: item.checked }} accessibilityLabel={t('cart.selectItem', { productName: item.productName })} onPress={() => onToggleCheck(item.id)} style={styles.checkbox}>
        <IconSymbol name={item.checked ? 'checkmark.circle.fill' : 'circle'} size={24} color={item.checked ? colors.primary : colors.fontColorDisabled} />
      </TouchableOpacity>
      <Image accessible accessibilityLabel={item.productName} source={{ uri: item.productPic }} style={styles.productImage} />
      <View style={styles.itemRight}>
        <Text numberOfLines={1} style={[styles.title, { color: colors.fontColorDark }]}>{item.productName}</Text>
        <Text style={[styles.attr, { color: colors.fontColorLight }]}>{item.spDataStr}</Text>
        <View style={styles.priceRow}>
          <Text style={[styles.price, { color: colors.primary }]}>¥{item.price}</Text>
          <QuantityStepper item={item} colors={colors} onUpdateQuantity={onUpdateQuantity} t={t} />
        </View>
      </View>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('cart.removeItem', { productName: item.productName })} onPress={() => onRemove([item.id])} style={styles.delBtn}><IconSymbol name="xmark" size={16} color={colors.fontColorLight} /></TouchableOpacity>
    </View>
  );
}

function CartItemList({ shoppingCartItems, colors, onToggleCheck, onUpdateQuantity, onRemove, t }: Pick<CartViewProps, 'shoppingCartItems' | 'colors' | 'onToggleCheck' | 'onUpdateQuantity' | 'onRemove'> & { t: Translate }) {
  return (
    <ScrollView style={styles.cartList} showsVerticalScrollIndicator={false}>
      {shoppingCartItems.map((item) => (
        <CartItemRow key={item.id} item={item} colors={colors} onToggleCheck={onToggleCheck} onUpdateQuantity={onUpdateQuantity} onRemove={onRemove} t={t} />
      ))}
      <View style={styles.footerSpacer} />
    </ScrollView>
  );
}

function goToCheckout(selectedItems: CheckoutItemParam[]) {
  if (selectedItems.length === 0) return;
  router.push({ pathname: '/checkout', params: { items: JSON.stringify(selectedItems) } });
}

function CartActionBar({ selectedItems, selectedTotal, isAllSelected, colors, onToggleAll, t }: Pick<CartViewProps, 'selectedItems' | 'colors' | 'onToggleAll'> & { selectedTotal: string; isAllSelected: boolean; t: Translate }) {
  return (
    <View style={[styles.actionSection, { backgroundColor: colors.card }]}>
      <TouchableOpacity accessibilityRole="checkbox" accessibilityState={{ checked: isAllSelected }} accessibilityLabel={t('cart.selectAll')} onPress={onToggleAll} style={styles.allCheck}>
        <IconSymbol name={isAllSelected ? 'checkmark.circle.fill' : 'circle'} size={24} color={isAllSelected ? colors.primary : colors.fontColorDisabled} />
        <Text style={[styles.allCheckText, { color: colors.fontColorBase }]}>{t('cart.selectAll')}</Text>
      </TouchableOpacity>
      <View style={styles.totalBox}>
        <Text style={[styles.totalLabel, { color: colors.fontColorDark }]}>
          {t('cart.total')}: <Text style={[styles.totalPrice, { color: colors.primary }]}>¥{selectedTotal}</Text>
        </Text>
      </View>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('cart.checkout')} accessibilityState={{ disabled: selectedItems.length === 0 }} disabled={selectedItems.length === 0} style={[styles.confirmBtn, { backgroundColor: colors.primary }]} onPress={() => goToCheckout(selectedItems)}>
        <Text style={styles.confirmBtnText}>{t('cart.checkout')}</Text>
      </TouchableOpacity>
    </View>
  );
}

function CartView(props: CartViewProps) {
  const { t, colors, loading, cartItems, shoppingCartItems, selectedItems, selectedTotalPrice, isAllItemSelected, onToggleAll, onToggleCheck, onUpdateQuantity, onRemove } = props;
  if (loading && cartItems.length === 0) return <LoadingView colors={colors} t={t} />;
  if (shoppingCartItems.length === 0) return <EmptyCartView colors={colors} t={t} onGoShopping={() => router.push('/(tabs)')} />;
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <CartItemList shoppingCartItems={shoppingCartItems} colors={colors} onToggleCheck={onToggleCheck} onUpdateQuantity={onUpdateQuantity} onRemove={onRemove} t={t} />
      <CartActionBar selectedItems={selectedItems} selectedTotal={selectedTotalPrice} isAllSelected={isAllItemSelected} colors={colors} onToggleAll={onToggleAll} t={t} />
    </SafeAreaView>
  );
}

export default function CartScreen() {
  const controller = useCartController();
  return <CartView {...controller} {...createCartHandlers(controller)} />;
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  empty: {
    justifyContent: 'center',
    alignItems: 'center',
  },
  emptyText: {
    marginTop: 20,
    fontSize: 16,
  },
  emptyBtn: {
    marginTop: 20,
    paddingHorizontal: 40,
    paddingVertical: 10,
    borderRadius: 20,
  },
  emptyBtnText: {
    color: '#fff',
    fontWeight: 'bold',
  },
  cartList: {
    paddingHorizontal: 15,
    paddingVertical: 10,
  },
  cartItem: {
    flexDirection: 'row',
    alignItems: 'center',
    padding: 15,
    borderRadius: 8,
    marginBottom: 10,
    position: 'relative',
  },
  checkbox: {
    marginRight: 10,
  },
  productImage: {
    width: 80,
    height: 80,
    borderRadius: 8,
  },
  itemRight: {
    flex: 1,
    marginLeft: 15,
  },
  title: {
    fontSize: 15,
    fontWeight: '500',
  },
  attr: {
    fontSize: 12,
    marginTop: 4,
  },
  priceRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginTop: 10,
  },
  price: {
    fontSize: 16,
    fontWeight: 'bold',
  },
  stepBox: {
    flexDirection: 'row',
    alignItems: 'center',
    borderRadius: 4,
  },
  stepBtn: {
    width: 30,
    height: 30,
    justifyContent: 'center',
    alignItems: 'center',
  },
  stepText: {
    fontSize: 18,
  },
  stepVal: {
    width: 40,
    textAlign: 'center',
    fontSize: 14,
  },
  delBtn: {
    position: 'absolute',
    top: 10,
    right: 10,
    padding: 5,
  },
  actionSection: {
    position: 'absolute',
    left: 15,
    right: 15,
    bottom: 20,
    height: 60,
    borderRadius: 30,
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 20,
    elevation: 8,
    shadowColor: '#000',
    shadowOpacity: 0.1,
    shadowRadius: 10,
  },
  allCheck: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  allCheckText: {
    marginLeft: 8,
    fontSize: 14,
  },
  totalBox: {
    flex: 1,
    alignItems: 'flex-end',
    paddingRight: 15,
  },
  totalLabel: {
    fontSize: 14,
  },
  totalPrice: {
    fontSize: 18,
    fontWeight: 'bold',
  },
  confirmBtn: {
    paddingHorizontal: 25,
    paddingVertical: 10,
    borderRadius: 20,
  },
  confirmBtnText: {
    color: '#fff',
    fontSize: 14,
    fontWeight: 'bold',
  },
  footerSpacer: {
    height: 120,
  },
});
