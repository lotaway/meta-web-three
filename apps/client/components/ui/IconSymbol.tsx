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
  shippingbox: 'inventory-2',
  'tag.fill': 'sell',
  bell: 'notifications',
  'bell.fill': 'notifications-active',
  'bell.slash': 'notifications-off',
  chatbubble: 'chat-bubble-outline',
  'star.fill': 'star',
  star: 'star-border',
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
