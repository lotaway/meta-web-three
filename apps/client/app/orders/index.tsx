import {
  View,
  Text,
  FlatList,
  TouchableOpacity,
  ActivityIndicator,
  Image
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { styles } from './orders.styles'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { type OrderDetailViewModel, type OrderItemViewModel } from '@/adapters/orderAdapter'
import { getStatusColor, getStatusText, STATUS_TABS, type OrderStatus } from './orders.helpers'
import { useOrdersController, type OrdersController } from '../orders.controller'

type OrdersViewProps = OrdersController
type AppColors = OrdersController['colors']
type Translate = OrdersController['t']
type AppRouter = OrdersController['router']

function OrdersHeader({ colors, t, router }: Pick<OrdersViewProps, 'colors' | 't' | 'router'>) {
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('common.back')} style={styles.backBtn} onPress={() => router.back()}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('orders.title')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

interface OrderTabProps {
  tab: OrderStatus
  activeTab: OrderStatus
  colors: AppColors
  t: Translate
  onSelectTab: (tab: OrderStatus) => void
}

function OrderTab({ tab, activeTab, colors, t, onSelectTab }: OrderTabProps) {
  return (
    <TouchableOpacity
      accessibilityRole="tab"
      accessibilityLabel={t(`orders.tab_${tab}`)}
      accessibilityState={{ selected: activeTab === tab }}
      style={[styles.tab, activeTab === tab && styles.tabActive]}
      onPress={() => onSelectTab(tab)}
    >
      <Text style={[styles.tabText, { color: activeTab === tab ? colors.primary : colors.textSecondary }]}>
        {t(`orders.tab_${tab}`)}
      </Text>
      {activeTab === tab && <View style={[styles.tabIndicator, { backgroundColor: colors.primary }]} />}
    </TouchableOpacity>
  )
}

function OrderTabBar({ activeTab, colors, t, onSelectTab }: Pick<OrdersViewProps, 'activeTab' | 'colors' | 't' | 'onSelectTab'>) {
  return (
    <View style={[styles.tabBar, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      {STATUS_TABS.map(tab => (
        <OrderTab key={tab} tab={tab} activeTab={activeTab} colors={colors} t={t} onSelectTab={onSelectTab} />
      ))}
    </View>
  )
}

function LoadingState({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator accessibilityLabel={t('common.loading')} size="large" color={colors.primary} />
    </View>
  )
}

function EmptyState({ colors, t, onGoShopping }: Pick<OrdersViewProps, 'colors' | 't' | 'onGoShopping'>) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="list.bullet.rectangle" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t('orders.no_orders')}</Text>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('orders.go_shopping')} style={[styles.goShoppingBtn, { backgroundColor: colors.primary }]} onPress={onGoShopping}>
        <Text style={styles.goShoppingBtnText}>{t('orders.go_shopping')}</Text>
      </TouchableOpacity>
    </View>
  )
}

function BorderActionButton({ label, colors, onPress, accessibilityLabel }: {
  label: string
  colors: AppColors
  onPress: () => void
  accessibilityLabel: string
}) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel}
      style={[styles.actionBtn, { borderColor: colors.border }]}
      onPress={event => {
        event.stopPropagation()
        onPress()
      }}
    >
      <Text style={[styles.actionBtnText, { color: colors.text }]}>{label}</Text>
    </TouchableOpacity>
  )
}

function PayActionButton({ label, colors, onPress }: { label: string; colors: AppColors; onPress: () => void }) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={label}
      style={[styles.actionBtn, styles.payBtn, { backgroundColor: colors.primary }]}
      onPress={event => {
        event.stopPropagation()
        onPress()
      }}
    >
      <Text style={styles.payBtnText}>{label}</Text>
    </TouchableOpacity>
  )
}

function ConfirmActionButton({ label, colors, onPress }: { label: string; colors: AppColors; onPress: () => void }) {
  return (
    <TouchableOpacity
      accessibilityRole="button"
      accessibilityLabel={label}
      style={[styles.actionBtn, styles.confirmBtn, { backgroundColor: colors.primary }]}
      onPress={event => {
        event.stopPropagation()
        onPress()
      }}
    >
      <Text style={styles.confirmBtnText}>{label}</Text>
    </TouchableOpacity>
  )
}

function OrderFooterActions({ item, colors, t, onCancel, onPay, onConfirmReceive, onRefund }: Pick<OrdersViewProps, 'colors' | 't' | 'onCancel' | 'onPay' | 'onConfirmReceive' | 'onRefund'> & { item: OrderDetailViewModel }) {
  return (
    <View style={styles.orderActions}>
      {item.status === 0 && (
        <>
          <BorderActionButton label={t('orders.cancel')} accessibilityLabel={t('orders.cancel')} colors={colors} onPress={() => onCancel(item.id)} />
          <PayActionButton label={t('orders.pay')} colors={colors} onPress={() => onPay(item.id)} />
        </>
      )}
      {item.status === 2 && (
        <ConfirmActionButton label={t('orders.confirm_receive')} colors={colors} onPress={() => onConfirmReceive(item.id)} />
      )}
      {(item.status === 1 || item.status === 2) && (
        <BorderActionButton label={t('orders.refund')} accessibilityLabel={t('orders.refund')} colors={colors} onPress={() => onRefund(item.id)} />
      )}
    </View>
  )
}

function OrderCardFooter({ item, colors, t, onCancel, onPay, onConfirmReceive, onRefund }: Pick<OrdersViewProps, 'colors' | 't' | 'onCancel' | 'onPay' | 'onConfirmReceive' | 'onRefund'> & { item: OrderDetailViewModel }) {
  return (
    <View style={[styles.orderFooter, { borderTopColor: colors.border }]}>
      <Text style={[styles.totalText, { color: colors.text }]}>
        {t('orders.total')}: <Text style={[styles.totalPrice, { color: colors.primary }]}>¥{item.payAmount || item.totalAmount}</Text>
      </Text>
      <OrderFooterActions item={item} colors={colors} t={t} onCancel={onCancel} onPay={onPay} onConfirmReceive={onConfirmReceive} onRefund={onRefund} />
    </View>
  )
}

function OrderProductRow({ product, colors }: { product: OrderItemViewModel; colors: AppColors }) {
  return (
    <View style={styles.orderItemRow}>
      <Image accessible accessibilityLabel={product.productName} source={{ uri: product.productPic || '' }} style={styles.productImage} />
      <View style={styles.productInfo}>
        <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>
          {product.productName}
        </Text>
        <View style={styles.productFooter}>
          <Text style={[styles.productPrice, { color: colors.primary }]}>¥{product.productPrice}</Text>
          <Text style={[styles.productQty, { color: colors.textSecondary }]}>x{product.productQuantity}</Text>
        </View>
      </View>
    </View>
  )
}

function OrderProductList({ item, colors, t }: { item: OrderDetailViewModel; colors: AppColors; t: Translate }) {
  return (
    <View style={styles.orderContent}>
      {item.orderItems.slice(0, 3).map((product, index) => (
        <OrderProductRow key={index} product={product} colors={colors} />
      ))}
      {item.orderItems.length > 3 && (
        <Text style={[styles.moreText, { color: colors.textSecondary }]}>
          {t('orders.more_items', { count: item.orderItems.length - 3 })}
        </Text>
      )}
    </View>
  )
}

function OrderCardHeader({ item, colors, t }: { item: OrderDetailViewModel; colors: AppColors; t: Translate }) {
  return (
    <View style={styles.orderHeader}>
      <Text style={[styles.orderNo, { color: colors.text }]}>
        {t('orders.order_no')}: {item.orderSn || item.id}
      </Text>
      <Text style={[styles.statusText, { color: getStatusColor(item.status, colors) }]}>
        {getStatusText(item.status, t)}
      </Text>
    </View>
  )
}

function OrderCard({ item, colors, t, onPress, onCancel, onPay, onConfirmReceive, onRefund }: Pick<OrdersViewProps, 'colors' | 't' | 'onCancel' | 'onPay' | 'onConfirmReceive' | 'onRefund'> & { item: OrderDetailViewModel; onPress: () => void }) {
  return (
    <View style={[styles.orderCard, { backgroundColor: colors.card, borderColor: colors.border }]}>
      <TouchableOpacity
        accessibilityRole="button"
        accessibilityLabel={t('orders.open_order', { orderNo: item.orderSn || item.id })}
        onPress={onPress}
      >
        <OrderCardHeader item={item} colors={colors} t={t} />
        <OrderProductList item={item} colors={colors} t={t} />
      </TouchableOpacity>
      <OrderCardFooter item={item} colors={colors} t={t} onCancel={onCancel} onPay={onPay} onConfirmReceive={onConfirmReceive} onRefund={onRefund} />
    </View>
  )
}

function ListFooterMessage({ colors, t }: { colors: AppColors; t: Translate }) {
  return (
    <View style={styles.footer}>
      <Text style={{ color: colors.textSecondary }}>{t('common.no_more_data')}</Text>
    </View>
  )
}

function ListFooter({ loadingMore, hasMore, ordersLength, colors, t }: {
  loadingMore: boolean
  hasMore: boolean
  ordersLength: number
  colors: AppColors
  t: Translate
}) {
  if (loadingMore) {
    return (
      <View style={styles.footer}>
        <ActivityIndicator accessibilityLabel={t('common.loading')} size="small" color={colors.primary} />
      </View>
    )
  }
  if (!hasMore && ordersLength > 0) return <ListFooterMessage colors={colors} t={t} />
  return null
}

function OrderList(props: OrdersViewProps) {
  const { orders, colors, t, onOrderPress, onLoadMore } = props
  return (
    <FlatList
      data={orders}
      keyExtractor={(item) => String(item.id)}
      renderItem={({ item }) => (
        <OrderCard item={item} colors={colors} t={t} onPress={() => onOrderPress(item.id)} onCancel={props.onCancel} onPay={props.onPay} onConfirmReceive={props.onConfirmReceive} onRefund={props.onRefund} />
      )}
      contentContainerStyle={styles.listContent}
      onEndReached={onLoadMore}
      onEndReachedThreshold={0.5}
      ListFooterComponent={<ListFooter {...props} ordersLength={orders.length} />}
    />
  )
}

function OrdersView(props: OrdersViewProps) {
  const { colors, orders, loading } = props
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <OrdersHeader {...props} />
      <OrderTabBar {...props} />
      {loading ? (
        <LoadingState colors={colors} t={props.t} />
      ) : orders.length === 0 ? (
        <EmptyState {...props} />
      ) : (
        <OrderList {...props} />
      )}
    </SafeAreaView>
  )
}

export default function OrdersScreen() {
  const controller = useOrdersController()
  return <OrdersView {...controller} />
}

