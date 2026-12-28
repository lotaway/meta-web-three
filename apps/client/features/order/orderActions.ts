import { Alert } from 'react-native'
import { useTranslation } from 'react-i18next'
import { apiClient } from '@/src/lib/api'
import { unwrapApiData } from '@/adapters/orderAdapter'

type Translate = ReturnType<typeof useTranslation>['t']

export async function cancelOrder(orderId: number, reload: () => void, t: Translate): Promise<void> {
  try {
    unwrapApiData(await apiClient.post<unknown>(`/mall-trade-service/order/cancel/${orderId}`))
    Alert.alert(t('common.success'), t('orders.cancel_success'))
    reload()
  } catch (error: unknown) {
    console.error('Failed to cancel order:', error)
    Alert.alert(t('common.error'), t('orders.cancel_failed'))
  }
}

export async function receiveOrder(orderId: number, reload: () => void, t: Translate): Promise<void> {
  try {
    unwrapApiData(await apiClient.post<unknown>(`/mall-trade-service/order/confirm-receive/${orderId}`))
    Alert.alert(t('common.success'), t('orders.confirm_receive_success'))
    reload()
  } catch (error: unknown) {
    console.error('Failed to confirm order receipt:', error)
    Alert.alert(t('common.error'), t('orders.confirm_receive_failed'))
  }
}

export function showCancelConfirm(orderId: number, reload: () => void, t: Translate): void {
  Alert.alert(
    t('orders.cancel_confirm_title'),
    t('orders.cancel_confirm_message'),
    [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('orders.confirm'), style: 'destructive', onPress: () => void cancelOrder(orderId, reload, t) }
    ]
  )
}

export function showReceiveConfirm(orderId: number, reload: () => void, t: Translate): void {
  Alert.alert(
    t('orders.confirm_receive_title'),
    t('orders.confirm_receive_message'),
    [
      { text: t('common.cancel'), style: 'cancel' },
      { text: t('orders.confirm'), onPress: () => void receiveOrder(orderId, reload, t) }
    ]
  )
}
