import type { WechatPayModuleType, WechatPayParams } from './WechatPayModule'

export class WechatPayModuleWeb implements WechatPayModuleType {
  init(_appId: string): void {
    throw new Error('WechatPayModule is not supported on web platform')
  }

  async isWechatInstalled(): Promise<boolean> {
    return false
  }

  async pay(_params: WechatPayParams): Promise<void> {
    throw new Error('WechatPayModule is not supported on web platform')
  }

  emitFinalConfirmEvent(_message: string): void {
    throw new Error('WechatPayModule is not supported on web platform')
  }
}

export default new WechatPayModuleWeb()
