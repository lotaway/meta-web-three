import {
  View,
  Text,
  ScrollView,
  StyleSheet,
} from 'react-native'
import { router } from 'expo-router'
import { useTranslation } from 'react-i18next'
import { SafeAreaView } from 'react-native-safe-area-context'
import AddressSection from '@/components/checkout/AddressSection'
import ProductListSection from '@/components/checkout/ProductListSection'
import CouponSection from '@/components/checkout/CouponSection'
import PaymentSection from '@/components/checkout/PaymentSection'
import SummarySection from '@/components/checkout/SummarySection'
import { useCheckoutController, type CheckoutColors, type CheckoutViewProps } from './checkout.controller'

function CouponArea(props: CheckoutViewProps) {
  return (
    <CouponSection
      selectedCoupon={props.selectedCoupon}
      colors={props.colors}
      couponModalVisible={props.couponModalVisible}
      availableCoupons={props.availableCoupons}
      loadingCoupons={props.loadingCoupons}
      onOpenCouponSelector={props.onOpenCouponSelector}
      onSelectCoupon={props.onSelectCoupon}
      onClearCoupon={props.onClearCoupon}
      onCloseModal={props.onCloseCouponModal}
    />
  )
}

function CheckoutAddress(props: CheckoutViewProps) {
  if (props.isExistingOrder) return null
  return (
    <AddressSection
      selectedAddress={props.selectedAddress}
      colors={props.colors}
      onPress={props.onSelectAddress}
      selectAddressLabel={props.t('cart.selectAddress')}
    />
  )
}

function CheckoutContent(props: CheckoutViewProps) {
  return (
    <ScrollView style={styles.content}>
      <CheckoutAddress {...props} />
      <ProductListSection orderInfo={props.orderInfo} colors={props.colors} />
      {!props.isExistingOrder && <CouponArea {...props} />}
      <PaymentSection
        selectedMethod={props.selectedMethod}
        colors={props.colors}
        onSelectMethod={props.onSelectMethod}
        t={props.t}
      />
    </ScrollView>
  )
}

function CheckoutView(props: CheckoutViewProps) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: props.colors.background }]}>
      <CheckoutContent {...props} />
      <SummarySection
        orderInfo={props.orderInfo}
        selectedCoupon={props.selectedCoupon}
        paying={props.paying}
        colors={props.colors}
        onSubmit={props.onPay}
      />
    </SafeAreaView>
  )
}

function CheckoutMessage({ colors, message }: { colors: CheckoutColors; message: string }) {
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <View style={styles.loading}>
        <Text style={{ color: colors.fontColorBase }}>{message}</Text>
      </View>
    </SafeAreaView>
  )
}

function getCheckoutMessage(loading: boolean, hasOrder: boolean, colors: CheckoutColors, t: ReturnType<typeof useTranslation>['t']) {
  if (loading) return <CheckoutMessage colors={colors} message={t('common.loading')} />
  if (!hasOrder) return <CheckoutMessage colors={colors} message={t('orders.not_found')} />
  return null
}

export default function CheckoutScreen() {
  const { t } = useTranslation()
  const controller = useCheckoutController()
  const { colors, checkoutItems, state, actions, isExistingOrder } = controller
  const message = getCheckoutMessage(state.loading, Boolean(state.orderInfo), colors, t)
  if (message) return message
  return <CheckoutView {...state} {...actions} colors={colors} checkoutItems={checkoutItems} isExistingOrder={isExistingOrder} orderInfo={state.orderInfo!} onSelectAddress={() => router.push('/address/list?source=checkout')} />
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
  },
  loading: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center',
  },
  content: {
    flex: 1,
    padding: 16,
  },
})
