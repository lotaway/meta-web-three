export type PayType = 'wechat' | 'alipay' | 'stripe'

export interface WechatPayInput {
  type: 'wechat'
  [key: string]: unknown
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

type SolveInput = { clientSecret: string; returnURL: string }
type PayArguments =
  | [type: 'wechat', params: Record<string, unknown>]
  | [type: 'alipay', params: string]
  | [type: 'stripe', params: SolveInput]

function webPayUnsupported(type: PayType): PayFailResult {
  return { status: 'fail', type, code: 'WEB_UNSUPPORTED', message: 'Native payment is unavailable on web' }
}

export async function pay(...args: PayArguments): Promise<PayResult> {
  return webPayUnsupported(args[0])
}
