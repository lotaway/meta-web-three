import React from 'react';
import { View, Text, StyleSheet } from 'react-native';
import { useTranslation } from 'react-i18next';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { ProductInfoRow } from './ProductInfoRow';

interface ProductDetails {
  name: string
  subTitle?: string
  price: number | string
  originalPrice?: number | string
  sale?: number
  stock?: number
}

interface ProductInfoProps {
  productDetails: ProductDetails;
  onOpenSKU: (type: 'cart' | 'buy') => void;
}

type AppColors = typeof Colors.light;

function ProductIntro({ productDetails, themeColors, t }: {
  productDetails: ProductDetails;
  themeColors: AppColors;
  t: (key: string) => string;
}) {
  return (
    <View style={[styles.introSection, { backgroundColor: themeColors.card }]}>
      <Text style={[styles.title, { color: themeColors.fontColorDark }]}>{productDetails.name}</Text>
      <Text style={[styles.subtitle, { color: themeColors.fontColorLight }]}>{productDetails.subTitle}</Text>
      <View style={styles.priceRow}>
        <Text style={[styles.priceTag, { color: themeColors.primary }]}>¥</Text>
        <Text style={[styles.priceValue, { color: themeColors.primary }]}>{productDetails.price}</Text>
        <Text style={[styles.originalPrice, { color: themeColors.fontColorLight }]}>¥{productDetails.originalPrice}</Text>
      </View>
      <ProductStats sale={productDetails.sale} stock={productDetails.stock} themeColors={themeColors} t={t} />
    </View>
  );
}

function ProductStats({ sale, stock, themeColors, t }: {
  sale?: number;
  stock?: number;
  themeColors: AppColors;
  t: (key: string) => string;
}) {
  return (
    <View style={[styles.statsBar, { borderTopColor: themeColors.border }]}>
      <Text style={[styles.statsText, { color: themeColors.fontColorLight }]}>{t('home.product.sales')}: {sale}</Text>
      <Text style={[styles.statsText, { color: themeColors.fontColorLight }]}>{t('home.product.stock')}: {stock}</Text>
    </View>
  );
}

function ProductInfoList({ themeColors, t, onOpenSKU }: {
  themeColors: AppColors;
  t: (key: string) => string;
  onOpenSKU: (type: 'cart' | 'buy') => void;
}) {
  return (
    <View style={[styles.cList, { backgroundColor: themeColors.card }]}>
      <ProductInfoRow title={t('home.product.buy_type')} content={t('home.product.select_specs')} showArrow colors={themeColors} onPress={() => onOpenSKU('cart')} />
      <ProductInfoRow title={t('home.product.params')} content={t('home.product.view')} showArrow colors={themeColors} />
      <ProductInfoRow
        title={t('home.product.coupons')}
        content={t('home.product.get_coupons')}
        showArrow
        colors={themeColors}
        contentStyle={{ color: themeColors.primary }}
      />
      <ProductInfoRow title={t('home.product.service')} content={t('home.product.service_content')} colors={themeColors} />
    </View>
  );
}

export function ProductInfo({ productDetails, onOpenSKU }: ProductInfoProps) {
  const { t } = useTranslation();
  const colorScheme = useColorScheme() ?? 'light';
  const themeColors = Colors[colorScheme];

  return (
    <View>
      <ProductIntro productDetails={productDetails} themeColors={themeColors} t={t} />
      <ProductInfoList themeColors={themeColors} t={t} onOpenSKU={onOpenSKU} />
    </View>
  );
}

const styles = StyleSheet.create({
  introSection: {
    padding: 20,
  },
  title: {
    fontSize: 20,
    fontWeight: 'bold',
    marginBottom: 8,
  },
  subtitle: {
    fontSize: 14,
    marginBottom: 15,
  },
  priceRow: {
    flexDirection: 'row',
    alignItems: 'baseline',
  },
  priceTag: {
    fontSize: 14,
    fontWeight: 'bold',
  },
  priceValue: {
    fontSize: 24,
    fontWeight: 'bold',
    marginHorizontal: 4,
  },
  originalPrice: {
    fontSize: 14,
    textDecorationLine: 'line-through',
    marginLeft: 10,
  },
  statsBar: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    marginTop: 20,
    paddingTop: 15,
    borderTopWidth: 1,

  },
  statsText: {
    fontSize: 12,
  },
  cList: {
    marginTop: 15,
    paddingHorizontal: 20,
  },
});
