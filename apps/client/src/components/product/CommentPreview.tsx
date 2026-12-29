import React, { useState, useEffect } from 'react';
import { View, Text, StyleSheet, Alert } from 'react-native';
import { IconSymbol } from '@/components/ui/IconSymbol';
import { Colors } from '@/constants/Colors';
import { useColorScheme } from '@/hooks/useColorScheme';
import { useTranslation } from 'react-i18next';
import { commentApi } from '@/api/generated';

type ProductComment = NonNullable<Awaited<ReturnType<typeof commentApi.listCommentsByProduct>>['data']>[number]
type AppColors = typeof Colors.light

interface CommentPreviewProps {
  productId?: number
}

async function fetchComments(productId: number): Promise<ProductComment[]> {
  const response = await commentApi.listCommentsByProduct({ productId })
  if (!Array.isArray(response.data)) throw new TypeError('Invalid product comments response')
  return response.data.slice(0, 3)
}

function reportCommentLoadFailure(error: unknown, t: ReturnType<typeof useTranslation>['t']) {
  console.error('Failed to load comments:', error)
  Alert.alert(t('common.error'), t('comment.load_failed'))
}

function CommentHeader({ countText, themeColors }: { countText: string; themeColors: AppColors }) {
  const { t } = useTranslation()
  return (
    <View style={styles.commentHeader}>
      <Text style={[styles.commentTitle, { color: themeColors.fontColorDark }]}>{t('comment.title')}</Text>
      <Text style={[styles.commentCount, { color: themeColors.fontColorLight }]}>{countText}</Text>
    </View>
  );
}

function EmptyComments({ themeColors }: { themeColors: AppColors }) {
  const { t } = useTranslation()
  return (
    <View style={[styles.commentSection, { backgroundColor: themeColors.card }]}>
      <CommentHeader countText={t('comment.no_reviews')} themeColors={themeColors} />
      <View style={styles.commentEmpty}>
        <IconSymbol name="chatbubble" size={40} color={themeColors.fontColorDisabled} />
        <Text style={[styles.commentEmptyText, { color: themeColors.fontColorDisabled }]}>
          {t('comment.no_reviews')}
        </Text>
      </View>
    </View>
  );
}

function CommentStars({ star, themeColors }: { star: number; themeColors: AppColors }) {
  return (
    <View style={styles.commentStars}>
      {[1, 2, 3, 4, 5].map((starValue) => (
        <IconSymbol
          key={starValue}
          name={starValue <= star ? 'star.fill' : 'star'}
          size={12}
          color={starValue <= star ? '#FFD700' : themeColors.fontColorDisabled}
        />
      ))}
    </View>
  );
}

function CommentUserRow({ comment, themeColors }: { comment: ProductComment; themeColors: AppColors }) {
  const { t } = useTranslation()
  return (
    <View style={styles.commentUserRow}>
      <View style={[styles.commentAvatar, { backgroundColor: themeColors.primary }]}>
        <Text style={styles.commentAvatarText}>
          {comment.memberNickName ? comment.memberNickName.charAt(0) : t('comment.anonymous_initial')}
        </Text>
      </View>
      <View style={styles.commentUserInfo}>
        <Text style={[styles.commentUserName, { color: themeColors.fontColorDark }]}>
          {comment.memberNickName || t('comment.anonymous_user')}
        </Text>
        <CommentStars star={comment.star} themeColors={themeColors} />
      </View>
    </View>
  );
}

function CommentItem({ comment, themeColors }: { comment: ProductComment; themeColors: AppColors }) {
  return (
    <View style={[styles.commentItem, { borderBottomColor: themeColors.border }]}>
      <CommentUserRow comment={comment} themeColors={themeColors} />
      <Text style={[styles.commentContent, { color: themeColors.fontColorDark }]} numberOfLines={2}>
        {comment.content}
      </Text>
      {comment.productAttribute && (
        <Text style={[styles.commentAttr, { color: themeColors.fontColorLight }]}>
          {comment.productAttribute}
        </Text>
      )}
    </View>
  );
}

interface CommentLoadContext {
  productId: number | undefined
  t: ReturnType<typeof useTranslation>['t']
  setComments: React.Dispatch<React.SetStateAction<ProductComment[]>>
  setLoading: React.Dispatch<React.SetStateAction<boolean>>
  setFailed: React.Dispatch<React.SetStateAction<boolean>>
}

function handleCommentLoadFailure(error: unknown, context: CommentLoadContext, isCurrent: () => boolean) {
  if (!isCurrent()) return
  context.setFailed(true)
  reportCommentLoadFailure(error, context.t)
}

function createCommentLoadEffect(context: CommentLoadContext) {
  let active = true
  context.setComments([])
  context.setFailed(false)
  if (context.productId === undefined) {
    context.setLoading(false)
    return () => { active = false }
  }
  context.setLoading(true)
  void fetchComments(context.productId)
    .then(result => { if (active) context.setComments(result) })
    .catch((error: unknown) => handleCommentLoadFailure(error, context, () => active))
    .finally(() => { if (active) context.setLoading(false) })
  return () => { active = false }
}

function useCommentLoadEffect(context: CommentLoadContext) {
  useEffect(() => createCommentLoadEffect(context), [
    context.productId, context.t, context.setComments, context.setLoading, context.setFailed
  ])
}

function useCommentState(productId: number | undefined, t: ReturnType<typeof useTranslation>['t']) {
  const [comments, setComments] = useState<ProductComment[]>([])
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)
  useCommentLoadEffect({ productId, t, setComments, setLoading, setFailed })
  return { comments, loading, failed }
}

export function CommentPreview({ productId }: CommentPreviewProps) {
  const { t } = useTranslation()
  const { comments, loading, failed } = useCommentState(productId, t)
  const themeColors = Colors[useColorScheme() ?? 'light']
  if (loading || failed) return null
  if (comments.length === 0) return <EmptyComments themeColors={themeColors} />
  return (
    <View style={[styles.commentSection, { backgroundColor: themeColors.card }]}>
      <CommentHeader countText={t('comment.reviews_count', { count: comments.length })} themeColors={themeColors} />
      {comments.map(comment => (
        <CommentItem key={comment.id} comment={comment} themeColors={themeColors} />
      ))}
    </View>
  )
}

const styles = StyleSheet.create({
  commentSection: {
    marginTop: 15,
    paddingHorizontal: 20,
    paddingVertical: 16,
  },
  commentHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    marginBottom: 16,
  },
  commentTitle: {
    fontSize: 16,
    fontWeight: '600',
  },
  commentCount: {
    fontSize: 12,
  },
  commentEmpty: {
    alignItems: 'center',
    paddingVertical: 20,
  },
  commentEmptyText: {
    fontSize: 14,
    marginTop: 8,
  },
  commentItem: {
    paddingVertical: 12,
    borderBottomWidth: 1,
    borderBottomColor: '#f5f5f5',
  },
  commentUserRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 8,
  },
  commentAvatar: {
    width: 32,
    height: 32,
    borderRadius: 16,
    justifyContent: 'center',
    alignItems: 'center',
  },
  commentAvatarText: {
    color: '#fff',
    fontSize: 14,
    fontWeight: '600',
  },
  commentUserInfo: {
    flex: 1,
    marginLeft: 10,
  },
  commentUserName: {
    fontSize: 14,
    fontWeight: '500',
    marginBottom: 2,
  },
  commentStars: {
    flexDirection: 'row',
  },
  commentContent: {
    fontSize: 14,
    lineHeight: 20,
    marginBottom: 4,
  },
  commentAttr: {
    fontSize: 12,
  },
});
