import React, { type ComponentProps } from 'react'
import { View, Text, TouchableOpacity } from 'react-native'
import MaterialIcons from '@expo/vector-icons/MaterialIcons'
import { useTranslation } from 'react-i18next'
import { Colors } from '@/constants/Colors'

type PayMethod = 'wechat' | 'alipay' | 'stripe'
type PaymentIconName = ComponentProps<typeof MaterialIcons>['name']

interface PayMethodOption {
  id: PayMethod
  name: string
  icon: PaymentIconName
}

interface PaymentSectionProps {
  selectedMethod: PayMethod
  colors: typeof Colors.light
  onSelectMethod: (method: PayMethod) => void
}

function MethodLabel({ method, isSelected, colors }: {
  method: PayMethodOption
  isSelected: boolean
  colors: typeof Colors.light
}) {
  return (
    <View style={styles.methodLeft}>
      <MaterialIcons
        name={method.icon}
        size={24}
        color={isSelected ? colors.primary : colors.fontColorBase}
      />
      <Text style={[styles.methodName, { color: colors.fontColorDark }, isSelected && { color: colors.primary }]}>
        {method.name}
      </Text>
    </View>
  )
}

function SelectionIcon({ isSelected, colors }: {
  isSelected: boolean
  colors: typeof Colors.light
}) {
  return (
    <MaterialIcons
      name={isSelected ? 'radio-button-checked' : 'radio-button-unchecked'}
      size={24}
      color={isSelected ? colors.primary : colors.fontColorDisabled}
    />
  )
}

function PayMethodItem({ method, selectedMethod, colors, onSelectMethod }: {
  method: PayMethodOption
  selectedMethod: PayMethod
  colors: typeof Colors.light
  onSelectMethod: (method: PayMethod) => void
}) {
  const isSelected = selectedMethod === method.id
  return (
    <TouchableOpacity
      accessibilityRole="radio"
      accessibilityLabel={method.name}
      accessibilityState={{ checked: isSelected }}
      style={[styles.methodItem, isSelected && { borderColor: colors.primary, borderWidth: 2 }]}
      onPress={() => onSelectMethod(method.id)}
    >
      <MethodLabel method={method} isSelected={isSelected} colors={colors} />
      <SelectionIcon isSelected={isSelected} colors={colors} />
    </TouchableOpacity>
  )
}

export default function PaymentSection({ selectedMethod, colors, onSelectMethod }: PaymentSectionProps) {
  const { t } = useTranslation()
  const methods: PayMethodOption[] = [
    { id: 'wechat', name: t('checkout.wechatPay'), icon: 'chat' },
    { id: 'alipay', name: t('checkout.alipay'), icon: 'account-balance-wallet' },
    { id: 'stripe', name: t('checkout.bankCard'), icon: 'credit-card' }
  ]
  return (
    <View style={[styles.section, { backgroundColor: colors.background }]}>
      <Text style={[styles.sectionTitle, { color: colors.fontColorDark }]}>
        {t('checkout.paymentMethod')}
      </Text>
      {methods.map(method => (
        <PayMethodItem
          key={method.id}
          method={method}
          selectedMethod={selectedMethod}
          colors={colors}
          onSelectMethod={onSelectMethod}
        />
      ))}
    </View>
  )
}

const styles = {
  section: {
    borderRadius: 12,
    padding: 16,
    marginBottom: 16
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600' as const,
    marginBottom: 12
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
    borderColor: '#eee'
  },
  methodLeft: {
    flexDirection: 'row' as const,
    alignItems: 'center' as const,
    gap: 12
  },
  methodName: {
    fontSize: 15
  }
}
