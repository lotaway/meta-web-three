import MaterialIcons from '@expo/vector-icons/MaterialIcons';
import { SymbolWeight, SymbolViewProps } from 'expo-symbols';
import { ComponentProps } from 'react';
import { OpaqueColorValue, type StyleProp, type TextStyle } from 'react-native';

type IconMapping = Record<SymbolViewProps['name'], ComponentProps<typeof MaterialIcons>['name']>;
export type IconSymbolName = keyof typeof MAPPING;

const MAPPING = {
  'house.fill': 'home',
  'paperplane.fill': 'send',
  'chevron.left.forwardslash.chevron.right': 'code',
  'chevron.right': 'chevron-right',
  'arrow.up.circle.fill': 'arrow-upward',
  'arrow.down.circle.fill': 'arrow-downward',
  'clock.arrow.circlepath': 'history',
  ticket: 'confirmation-number',
  'message.fill': 'chat',
  'wallet.pass': 'account-balance-wallet',
  creditcard: 'credit-card',
  'list.bullet.rectangle': 'list-alt',
  shippingbox: 'local-shipping',
  'arrow.counterclockwise': 'history',
  'chevron.left': 'chevron-left',
  gear: 'settings',
  'tag.fill': 'sell',
  bell: 'notifications',
  'bell.fill': 'notifications-active',
  'bell.slash': 'notifications-off',
  chatbubble: 'chat-bubble-outline',
  'star.fill': 'star',
  star: 'star-border',
  'wallet.pass.fill': 'account-balance-wallet',
  'ticket.fill': 'confirmation-number',
  'mappin.and.ellipse': 'location-on',
  'clock.fill': 'access-time',
  'heart.fill': 'favorite',
  'star.bubble.fill': 'rate-review',
  globe: 'language',
  faceid: 'face',
  'gearshape.fill': 'settings',
  'bubble.left.fill': 'chat-bubble',
  'checkmark.seal.fill': 'verified',
  magnifyingglass: 'search',
  'qrcode.viewfinder': 'qr-code-scanner',
  photo: 'image',
  'cart.fill': 'shopping-cart',
  'lock.slash.fill': 'lock-open',
  'chevron.up': 'expand-less',
  'chevron.down': 'expand-more',
  'person.circle.fill': 'account-circle',
  'checkmark.shield.fill': 'verified-user',
  xmark: 'close',
  'xmark.circle.fill': 'cancel',
  'location.fill': 'location-on',
  pencil: 'edit',
  'checkmark.circle.fill': 'check-circle',
  circle: 'radio-button-unchecked',
  'house': 'home',
  'cart': 'shopping-cart',
  'message': 'chat',
  'heart': 'favorite-border',
  'wand.and.stars': 'auto-awesome',
  'lock.shield.fill': 'shield',
  'apple.logo': 'phone-iphone',
} as IconMapping;

export function IconSymbol({
  name,
  size = 24,
  color,
  style,
}: {
  name: IconSymbolName;
  size?: number;
  color: string | OpaqueColorValue;
  style?: StyleProp<TextStyle>;
  weight?: SymbolWeight;
}) {
  return <MaterialIcons color={color} size={size} name={MAPPING[name]} style={style} />;
}
