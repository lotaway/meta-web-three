import React, { useEffect, useState } from 'react';
import { View, Text, StyleSheet, ScrollView, TouchableOpacity, ActivityIndicator, useWindowDimensions } from 'react-native';
import { useTranslation } from 'react-i18next';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { recommendationHooks } from '@/lib/api/graphql-hooks'
import { useAuth } from '@/contexts/AuthContext';
import { router } from 'expo-router';
import type { Query } from '@/src/generated/graphql/types';

type RecommendationsBySceneQuery = Pick<Query, 'recommendationsByScene'>
type RecommendationItem = NonNullable<NonNullable<RecommendationsBySceneQuery['recommendationsByScene']>[number]>
type AppColors = typeof Colors.light

function getRecommendationCardWidth(width: number) {
  return Math.min((width - 50) / 2, 220)
}

interface RelatedProductsProps {
  userId?: number;
  scene?: string;
}

function LoadingState({ colors }: { colors: AppColors }) {
  return (
    <View style={styles.centerContent}>
      <ActivityIndicator size="small" color={colors.primary} />
    </View>
  );
}

function EmptyState({ colors }: { colors: AppColors }) {
  const { t } = useTranslation();
  return (
    <View style={styles.centerContent}>
      <Text style={[styles.placeholder, { color: colors.fontColorLight }]}>
        {t('home.product.related.empty')}
      </Text>
    </View>
  );
}

interface CardContentProps {
  item: RecommendationItem
  productIdNum: number
  colors: AppColors
}

function RecommendationPlaceholder({ productIdNum, cardWidth, colors }: { productIdNum: number; cardWidth: number; colors: AppColors }) {
  return (
    <View style={[styles.imagePlaceholder, { width: cardWidth, height: cardWidth, backgroundColor: colors.primary + '15' }]}>
      <Text style={[styles.imagePlaceholderText, { color: colors.primary }]}>
        #{productIdNum}
      </Text>
    </View>
  );
}

function CardContent({ item, productIdNum, colors }: CardContentProps) {
  const { t } = useTranslation();
  const { width } = useWindowDimensions();
  const cardWidth = getRecommendationCardWidth(width);
  return (
    <>
      <RecommendationPlaceholder productIdNum={productIdNum} cardWidth={cardWidth} colors={colors} />
      <View style={styles.cardInfo}>
        <Text numberOfLines={2} style={[styles.cardReason, { color: colors.fontColorDark }]}>
          {item?.reason || t('home.product.related.fallback_reason', { id: productIdNum })}
        </Text>
        <Text style={[styles.cardScore, { color: colors.primary }]}>
          {t('home.product.related.score', { score: Number(item?.score ?? 0).toFixed(2) })}
        </Text>
      </View>
    </>
  );
}

interface RecommendationCardProps {
  item: RecommendationItem
  colors: AppColors
}

function createRecommendationPressHandler(item: RecommendationItem, productId: number) {
  return () => {
    if (item.id != null && Number.isSafeInteger(Number(item.id)) && Number(item.id) > 0) {
      recommendationHooks.markClicked(Number(item.id)).catch(error => {
        console.error('Failed to record recommendation click:', error)
      })
    }
    router.push({ pathname: '/product/[id]', params: { id: productId } })
  }
}

function RecommendationCard({ item, colors }: RecommendationCardProps) {
  const { width } = useWindowDimensions()
  const { t } = useTranslation()
  const cardWidth = getRecommendationCardWidth(width)
  const productIdNum = Number(item.productId)
  if (!Number.isSafeInteger(productIdNum) || productIdNum <= 0) return null
  const accessibilityLabel = item.reason?.trim() || t('home.product.related.title')
  const handlePress = createRecommendationPressHandler(item, productIdNum)
  return (
    <TouchableOpacity
      style={[styles.card, { width: cardWidth, backgroundColor: colors.background }]}
      onPress={handlePress}
      accessibilityRole="button"
      accessibilityLabel={accessibilityLabel}
    >
      <CardContent item={item} productIdNum={productIdNum} colors={colors} />
    </TouchableOpacity>
  );
}

function RecommendationList({ items, colors }: { items: RecommendationItem[]; colors: AppColors }) {
  return (
    <ScrollView horizontal showsHorizontalScrollIndicator={false} style={styles.scrollList}>
      {items.map((item, index) => (
        <RecommendationCard key={item?.id ?? index} item={item} colors={colors} />
      ))}
    </ScrollView>
  );
}

async function loadSceneRecommendations(
  userId: number,
  scene: string,
  setRecommendations: React.Dispatch<React.SetStateAction<RecommendationItem[]>>,
  setLoading: React.Dispatch<React.SetStateAction<boolean>>,
  isMounted: () => boolean
) {
  try {
    const data = await recommendationHooks.getRecommendationsByScene(userId, scene, 10)
    const items = (data.recommendationsByScene ?? []).filter((item): item is RecommendationItem => item !== null)
    if (isMounted()) setRecommendations(items)
  } catch (error: unknown) {
    if (!isMounted()) return
    console.error('Failed to load related product recommendations:', error)
    setRecommendations([])
  } finally {
    if (isMounted()) setLoading(false)
  }
}

function useRecommendationLoader(
  userId: number | null,
  scene: string,
  setRecommendations: React.Dispatch<React.SetStateAction<RecommendationItem[]>>,
  setLoading: React.Dispatch<React.SetStateAction<boolean>>
) {
  useEffect(() => {
    if (!userId) {
      setRecommendations([])
      setLoading(false)
      return
    }
    let mounted = true
    const isMounted = () => mounted
    setLoading(true)
    loadSceneRecommendations(userId, scene, setRecommendations, setLoading, isMounted)
    return () => { mounted = false }
  }, [userId, scene, setRecommendations, setLoading])
}

function useRecommendations(userId: number | null, scene: string) {
  const [recommendations, setRecommendations] = useState<RecommendationItem[]>([])
  const [loading, setLoading] = useState(true)
  useRecommendationLoader(userId, scene, setRecommendations, setLoading)
  return { recommendations, loading }
}

function RelatedProductsHeader({ colors, t }: { colors: AppColors; t: (key: string) => string }) {
  return (
    <View style={styles.header}>
      <View style={styles.headerLine} />
      <Text style={[styles.headerText, { color: colors.fontColorDark }]}>
        {t('home.product.related.title')}
      </Text>
      <View style={styles.headerLine} />
    </View>
  );
}

function RelatedContent({ loading, recommendations, colors }: {
  loading: boolean;
  recommendations: RecommendationItem[];
  colors: AppColors;
}) {
  if (loading) return <LoadingState colors={colors} />;
  if (recommendations.length === 0) return <EmptyState colors={colors} />;
  return <RecommendationList items={recommendations} colors={colors} />;
}

export function RelatedProducts({ userId, scene = 'similar' }: RelatedProductsProps) {
  const { t } = useTranslation();
  const { userId: authenticatedUserId } = useAuth()
  const colorScheme = useColorScheme() ?? 'light';
  const themeColors = Colors[colorScheme];
  const { recommendations, loading } = useRecommendations(userId ?? authenticatedUserId, scene);

  return (
    <View style={[styles.container, { backgroundColor: themeColors.card }]}>
      <RelatedProductsHeader colors={themeColors} t={t} />
      <View style={styles.content}>
        <RelatedContent loading={loading} recommendations={recommendations} colors={themeColors} />
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    marginTop: 15,
    paddingVertical: 20,
  },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 20,
  },
  headerLine: {
    width: 50,
    height: 1,
    backgroundColor: '#ddd',
    marginHorizontal: 15,
  },
  headerText: {
    fontSize: 16,
    fontWeight: '600',
  },
  content: {
    paddingHorizontal: 20,
    minHeight: 80,
  },
  centerContent: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 20,
  },
  placeholder: {
    fontSize: 14,
  },
  scrollList: {
    paddingBottom: 10,
  },
  card: {
    marginRight: 10,
    borderRadius: 8,
    overflow: 'hidden',
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: '#eee',
  },
  imagePlaceholder: {
    justifyContent: 'center',
    alignItems: 'center',
  },
  imagePlaceholderText: {
    fontSize: 16,
    fontWeight: '600',
  },
  cardInfo: {
    padding: 8,
  },
  cardReason: {
    fontSize: 13,
    lineHeight: 18,
  },
  cardScore: {
    fontSize: 12,
    fontWeight: '600',
    marginTop: 4,
  },
});
