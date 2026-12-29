import { ActivityIndicator, Image, Text, TouchableOpacity, View } from 'react-native'
import { useTranslation } from 'react-i18next'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'
import type { ProductDTO } from '@/src/generated/api/models'
import type { WithRequiredId } from '@/adapters/requiredId'
import { styles } from './search.styles'

export type SearchError = 'keyword' | 'image' | null

type SearchStatusProps = {
  colors: typeof Colors.light
  t: ReturnType<typeof useTranslation>['t']
}

type ProductCardProps = SearchStatusProps & {
  item: WithRequiredId<ProductDTO>
  handleProductPress: (productId: number) => void
}

export function ProductCard({ item, colors, handleProductPress }: ProductCardProps) {
  return (
    <TouchableOpacity style={[styles.productCard, { backgroundColor: colors.card }]} onPress={() => handleProductPress(item.id)} accessibilityRole="button" accessibilityLabel={item.name}>
      <Image accessible={false} source={{ uri: item.imageUrl || '' }} style={styles.productImage} />
      <View style={styles.productInfo}>
        <Text numberOfLines={2} style={[styles.productName, { color: colors.text }]}>
          {item.name}
        </Text>
        <Text style={[styles.productPrice, { color: colors.primary }]}>
          ¥{item.price}
        </Text>
        {item.marketPrice && Number(item.marketPrice) > Number(item.price || 0) && (
          <Text style={[styles.productOriginalPrice, { color: colors.textSecondary }]}>
            ¥{item.marketPrice}
          </Text>
        )}
      </View>
    </TouchableOpacity>
  )
}

export function LoadingState({ isImageSearching, colors, t }: SearchStatusProps & { isImageSearching: boolean }) {
  return (
    <View style={styles.loadingContainer}>
      <ActivityIndicator size="large" color={colors.primary} />
      <Text style={[styles.loadingText, { color: colors.textSecondary }]}>
        {isImageSearching ? t('search.ai_image_searching') : t('search.loading')}
      </Text>
    </View>
  )
}

export function SearchErrorBanner({ searchError, hasResults, colors, t }: SearchStatusProps & { searchError: SearchError; hasResults: boolean }) {
  if (!searchError || !hasResults) return null
  const message = searchError === 'keyword' ? t('search.failed') : t('search.image_search_failed')
  return <Text style={[styles.errorText, { color: colors.textSecondary }]}>{message}</Text>
}

export function EmptyState({ colors, t, searchError }: SearchStatusProps & { searchError: SearchError }) {
  return (
    <View style={styles.emptyContainer}>
      <IconSymbol name="magnifyingglass" size={60} color={colors.textSecondary} />
      <Text style={[styles.emptyText, { color: colors.textSecondary }]}>{t(searchError === 'keyword' ? 'search.failed' : searchError === 'image' ? 'search.image_search_failed' : 'search.no_results')}</Text>
    </View>
  )
}
