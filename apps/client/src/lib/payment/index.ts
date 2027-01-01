import WechatPayModule, { type WechatPayParams } from 'wechat-pay-module'
import AlipayModule from 'alipay-module'
import { confirmPayment } from '@stripe/stripe-react-native'
import { ALIPAY_APP_ID, WECHAT_APP_ID } from '@/api/generated'

export type PayType = 'wechat' | 'alipay' | 'stripe'

export interface WechatPayInput extends WechatPayParams {
  type: 'wechat'
}

export interface AlipayInput {
  type: 'alipay'
  orderString: string
}

export interface StripeInput {
  type: 'stripe'
  clientSecret: string
  returnURL: string
}

export type PayInput = WechatPayInput | AlipayInput | StripeInput

export interface PaySuccessResult {
  status: 'success'
  type: PayType
  transactionId?: string
}

export interface PayCancelResult {
  status: 'cancel'
  type: PayType
}

export interface PayPendingResult {
  status: 'pending'
  type: PayType
  code?: string
  message?: string
}

export interface PayFailResult {
  status: 'fail'
  type: PayType
  code?: string
  message?: string
}

export type PayResult = PaySuccessResult | PayCancelResult | PayPendingResult | PayFailResult

type WechatRuntimeParams = WechatPayParams & { appId?: string }
type StripePayParams = { clientSecret: string; returnURL: string }
type PayArguments =
  | [type: 'wechat', params: WechatPayParams]
  | [type: 'alipay', params: string]
  | [type: 'stripe', params: StripePayParams]

interface StripePaymentOutcome {
  id?: string
  status?: string
}

interface StripeConfirmErrorOutcome {
  code?: string
  message?: string
}

function getPaymentError(error: unknown): StripeConfirmErrorOutcome {
  if (typeof error !== 'object' || error === null) return {}
  const details = error as Record<string, unknown>
  return {
    code: typeof details.code === 'string' ? details.code : undefined,
    message: typeof details.message === 'string' ? details.message : undefined,
  }
}

function payFail(type: PayType, code?: string, message?: string): PayFailResult {
  return { status: 'fail', type, code, message }
}

function payCancel(type: PayType): PayCancelResult {
  return { status: 'cancel', type }
}

function toStripeOutcome(
  paymentIntent: StripePaymentOutcome | undefined,
  error: StripeConfirmErrorOutcome | undefined
): PayResult {
  if (error) {
    if (error.code === 'cancelled') return payCancel('stripe')
    return payFail('stripe', error.code, error.message)
  }
  if (paymentIntent?.status === 'succeeded') {
    return { status: 'success', type: 'stripe', transactionId: paymentIntent.id }
  }
  return payFail('stripe', paymentIntent?.status, 'Payment not completed')
}

export async function pay(...args: PayArguments): Promise<PayResult> {
  switch (args[0]) {
    case 'wechat':
      return wechatPay(args[1])
    case 'alipay':
      return alipayPay(args[1])
    case 'stripe':
      return stripePay(args[1])
  }
}

async function resolveWechatAppId(runtimeParams: WechatRuntimeParams): Promise<string | PayResult> {
  const appId = runtimeParams.appId || WECHAT_APP_ID
  if (!appId) return payFail('wechat', 'APP_ID_MISSING', 'WeChat App ID is not configured')
  if (!(await WechatPayModule.isWechatInstalled())) return payFail('wechat', 'WECHAT_UNAVAILABLE', 'WeChat Pay is unavailable on this device')
  return appId
}

async function wechatPay(params: WechatPayParams): Promise<PayResult> {
  const runtimeParams = params as WechatRuntimeParams
  try {
    const appId = await resolveWechatAppId(runtimeParams)
    if (typeof appId !== 'string') return appId
    WechatPayModule.init(appId)
    await WechatPayModule.pay(runtimeParams)
    return { status: 'success', type: 'wechat' }
  } catch (error: unknown) {
    const details = getPaymentError(error)
    if (details.code === 'USER_CANCEL') return payCancel('wechat')
    return payFail('wechat', details.code, details.message)
  }
}

async function alipayPay(
  orderString: string
): Promise<PayResult> {
  try {
    if (!ALIPAY_APP_ID) return payFail('alipay', 'APP_ID_MISSING', 'Alipay App ID is not configured')
    AlipayModule.init(ALIPAY_APP_ID)
    const result = await AlipayModule.pay({ orderString })
    return { status: 'success', type: 'alipay', transactionId: result }
  } catch (error: unknown) {
    const details = getPaymentError(error)
    if (details.code === '6001') return payCancel('alipay')
    if (details.code === '8000') return { status: 'pending', type: 'alipay', code: details.code, message: details.message }
    return payFail('alipay', details.code, details.message)
  }
}

async function stripePay(
  params: { clientSecret: string; returnURL: string }
): Promise<PaySuccessResult | PayCancelResult | PayFailResult> {
  try {
    const { paymentIntent, error } = await confirmPayment({
      clientSecret: params.clientSecret,
      returnURL: params.returnURL
    })
    return toStripeOutcome(paymentIntent, error)
  } catch (error: unknown) {
    const details = getPaymentError(error)
    return payFail('stripe', details.code, details.message)
  }
}
