import React from 'react'
import { useTranslation } from 'react-i18next'
import { View, Text, TouchableOpacity } from 'react-native'
import { IconSymbol, type IconSymbolName } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'

type PayMethod = 'wechat' | 'alipay' | 'stripe'
type Translate = ReturnType<typeof useTranslation>['t']

interface PayMethodOption {
  id: PayMethod
  labelKey: string
  icon: IconSymbolName
  available: boolean
}

const PAY_METHODS: PayMethodOption[] = [
  { id: 'wechat', labelKey: 'orders.pay_type_wechat', icon: 'message.fill', available: false },
  { id: 'alipay', labelKey: 'orders.pay_type_alipay', icon: 'wallet.pass', available: true },
  { id: 'stripe', labelKey: 'orders.pay_type_stripe', icon: 'creditcard', available: true },
]

interface PaymentSectionProps {
  selectedMethod: PayMethod
  colors: typeof Colors.light
  onSelectMethod: (method: PayMethod) => void
  t: Translate
}

function SelectionIcon({
  isSelected,
  colors,
}: {
  isSelected: boolean
  colors: typeof Colors.light
}) {
  return (
    <IconSymbol
      name={isSelected ? 'checkmark.circle.fill' : 'circle'}
      size={24}
      color={isSelected ? colors.primary : colors.fontColorDisabled}
    />
  )
}

function MethodLabel({ method, isSelected, colors, label, unavailableLabel }: {
  method: PayMethodOption; isSelected: boolean; colors: typeof Colors.light; label: string; unavailableLabel: string
}) {
  return (
    <View style={styles.methodLeft}>
      <IconSymbol
        name={method.icon}
        size={24}
        color={isSelected ? colors.primary : colors.fontColorBase}
      />
      <View>
        <Text style={[styles.methodName, { color: colors.fontColorDark }, isSelected && { color: colors.primary }]}>
          {label}
        </Text>
        {!method.available && <Text style={[styles.methodUnavailable, { color: colors.fontColorDisabled }]}>{unavailableLabel}</Text>}
      </View>
    </View>
  )
}

interface PayMethodItemProps {
  method: PayMethodOption
  selectedMethod: PayMethod
  colors: typeof Colors.light
  onSelectMethod: (method: PayMethod) => void
  t: (key: string) => string
}

function PayMethodItem({ method, selectedMethod, colors, onSelectMethod, t }: PayMethodItemProps) {
  const isSelected = selectedMethod === method.id
  return (
    <TouchableOpacity
      style={[styles.methodItem, isSelected && { borderColor: colors.primary, borderWidth: 2 }]}
      onPress={() => method.available && onSelectMethod(method.id)}
      disabled={!method.available}
      accessibilityRole="radio"
      accessibilityLabel={method.available ? t(method.labelKey) : `${t(method.labelKey)}, ${t('orders.payment_method_unavailable')}`}
      accessibilityState={{ selected: isSelected, disabled: !method.available }}
    >
      <MethodLabel method={method} isSelected={isSelected} colors={colors} label={t(method.labelKey)} unavailableLabel={t('orders.payment_method_unavailable')} />
      <SelectionIcon isSelected={isSelected} colors={colors} />
    </TouchableOpacity>
  )
}

export default function PaymentSection({ selectedMethod, colors, onSelectMethod, t }: PaymentSectionProps) {
  return (
    <View style={[styles.section, { backgroundColor: colors.background }]}>
      <Text style={[styles.sectionTitle, { color: colors.fontColorDark }]}>
        {t('orders.pay_type')}
      </Text>
      {PAY_METHODS.map((method) => (
        <PayMethodItem
          key={method.id}
          method={method}
          selectedMethod={selectedMethod}
          colors={colors}
          onSelectMethod={onSelectMethod}
          t={t}
        />
      ))}
    </View>
  )
}

const styles = {
  section: {
    borderRadius: 12,
    padding: 16,
    marginBottom: 16,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600' as const,
    marginBottom: 12,
  },
  methodItem: {
    flexDirection: 'row' as const,
    alignItems: 'center' as const,
    justifyContent: 'space-between' as const,
    paddingVertical: 12,
    paddingHorizontal: 12,
    marginBottom: 8,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: '#eee',
  },
  methodLeft: {
    flexDirection: 'row' as const,
    alignItems: 'center' as const,
    gap: 12,
  },
  methodName: {
    fontSize: 15,
  },
  methodUnavailable: {
    fontSize: 12,
    marginTop: 2,
  },
}
