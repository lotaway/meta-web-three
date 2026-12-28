import React, { useState } from 'react'
import {
  View,
  Text,
  StyleSheet,
  ScrollView,
  TouchableOpacity,
  TextInput,
  Alert,
  ActivityIndicator,
  Image,
} from 'react-native'
import { SafeAreaView } from 'react-native-safe-area-context'
import { useTranslation } from 'react-i18next'
import { router, useLocalSearchParams } from 'expo-router'
import { IconSymbol } from '@/components/ui/IconSymbol'
import { Colors } from '@/constants/Colors'
import { useColorScheme } from '@/hooks/useColorScheme'
import { commentApi } from '@/api/generated'
import { useAuth } from '@/contexts/AuthContext'
import * as ImagePicker from 'expo-image-picker'

type AppColors = typeof Colors.light
type SetImages = React.Dispatch<React.SetStateAction<string[]>>
type SetBoolean = React.Dispatch<React.SetStateAction<boolean>>
type AppRouter = typeof router
type Translate = ReturnType<typeof useTranslation>['t']
type RouteParam = string | string[] | undefined

interface OrderItem {
  productId: number
  productName: string
  productPic: string
}

function buildCommentPayload(userId: number, productId: number, productName: string, rating: number, content: string, images: string[], productAttr: string) {
  return {
    xUserId: userId,
    commentParam: {
      productId,
      productName,
      star: rating,
      content: content.trim(),
      pics: images.join(','),
      productAttribute: productAttr || undefined,
    },
  }
}

async function submitComment(
  payload: ReturnType<typeof buildCommentPayload>,
  setSubmitting: SetBoolean,
  routerInstance: AppRouter,
  t: Translate
): Promise<void> {
  setSubmitting(true)
  try {
    await commentApi.addComment(payload)
    Alert.alert(t('common.success'), t('orders.review_submit_success'), [
      { text: t('common.ok'), onPress: () => routerInstance.back() },
    ])
  } catch (error: unknown) {
    Alert.alert(t('common.error'), error instanceof Error ? error.message : t('orders.review_submit_failed'))
  } finally {
    setSubmitting(false)
  }
}

async function pickReviewImage(images: string[], setImages: SetImages, t: Translate): Promise<void> {
  if (images.length >= 5) {
    Alert.alert(t('common.tip'), t('orders.review_image_limit'))
    return
  }
  try {
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsEditing: true,
      aspect: [1, 1],
      quality: 0.8,
    })
    if (!result.canceled && result.assets[0]) setImages([...images, result.assets[0].uri])
  } catch (error: unknown) {
    console.error('Failed to select review image:', error)
    Alert.alert(t('common.error'), t('orders.review_image_pick_failed'))
  }
}

function removeReviewImage(index: number, images: string[], setImages: SetImages) {
  setImages(images.filter((_, i) => i !== index))
}

function getRatingText(rating: number, t: Translate): string {
  const ratingKeys: Record<number, string> = {
    5: 'orders.review_rating_5',
    4: 'orders.review_rating_4',
    3: 'orders.review_rating_3',
    2: 'orders.review_rating_2',
    1: 'orders.review_rating_1',
  }
  return t(ratingKeys[rating] || 'orders.review_rating_1')
}

function useReviewState() {
  const [rating, setRating] = useState(5)
  const [content, setContent] = useState('')
  const [images, setImages] = useState<string[]>([])
  const [submitting, setSubmitting] = useState(false)
  const [productAttr, setProductAttr] = useState('')
  return { rating, setRating, content, setContent, images, setImages, submitting, setSubmitting, productAttr, setProductAttr }
}

type ReviewState = ReturnType<typeof useReviewState>

function submitReviewFromForm(userId: number | null, productId: number, productName: string, state: ReviewState, t: Translate) {
  if (!Number.isSafeInteger(productId) || productId <= 0) {
    Alert.alert(t('common.error'), t('orders.review_invalid_product'))
    return
  }
  if (!userId) {
    Alert.alert(t('common.tip'), t('orders.review_login_required'))
    return
  }
  if (state.content.trim().length === 0) {
    Alert.alert(t('common.tip'), t('orders.review_content_required'))
    return
  }
  const payload = buildCommentPayload(userId, productId, productName, state.rating, state.content, state.images, state.productAttr)
  submitComment(payload, state.setSubmitting, router, t)
}

function createReviewActions(userId: number | null, productId: number, productName: string, state: ReviewState, t: Translate) {
  return {
    onBack: () => router.back(),
    onRate: state.setRating,
    onContentChange: state.setContent,
    onPickImage: () => pickReviewImage(state.images, state.setImages, t),
    onRemoveImage: (index: number) => removeReviewImage(index, state.images, state.setImages),
    onSubmit: () => submitReviewFromForm(userId, productId, productName, state, t),
  }
}

type ReviewActions = ReturnType<typeof createReviewActions>

function getRouteParam(value: RouteParam): string {
  const first = Array.isArray(value) ? value[0] : value
  return typeof first === 'string' ? first : ''
}

function parseRouteId(value: RouteParam): number {
  const id = Number(getRouteParam(value))
  return Number.isSafeInteger(id) && id > 0 ? id : 0
}

function useReviewController() {
  const { t } = useTranslation()
  const colors = Colors[useColorScheme() ?? 'light']
  const params = useLocalSearchParams()
  const { userId } = useAuth()
  const productId = parseRouteId(params.productId)
  const productName = getRouteParam(params.productName)
  const productPic = getRouteParam(params.productPic)
  const state = useReviewState()
  const actions = createReviewActions(userId, productId, productName, state, t)
  return { colors, productId, productName, productPic, ...state, ...actions }
}

interface ReviewViewProps extends ReviewActions {
  colors: AppColors
  productName: string
  productPic: string
  rating: number
  content: string
  images: string[]
  submitting: boolean
}

function ReviewHeader({ colors, onBack }: Pick<ReviewViewProps, 'colors' | 'onBack'>) {
  const { t } = useTranslation()
  return (
    <View style={[styles.header, { backgroundColor: colors.background, borderBottomColor: colors.border }]}>
      <TouchableOpacity style={styles.backBtn} onPress={onBack} accessibilityRole="button" accessibilityLabel={t('auth.back')}>
        <IconSymbol name="chevron.left" size={24} color={colors.text} />
      </TouchableOpacity>
      <Text style={[styles.headerTitle, { color: colors.text }]}>{t('orders.review_product')}</Text>
      <View style={styles.headerRight} />
    </View>
  )
}

function ProductInfoSection({ productPic, productName, colors }: Pick<ReviewViewProps, 'productPic' | 'productName' | 'colors'>) {
  return (
    <View style={[styles.productSection, { backgroundColor: colors.background }]}>
      <Image source={{ uri: productPic }} style={styles.productImage} accessibilityLabel={productName} />
      <View style={styles.productInfo}>
        <Text style={[styles.productName, { color: colors.fontColorDark }]} numberOfLines={2}>
          {productName}
        </Text>
      </View>
    </View>
  )
}

function StarRow({ rating, colors, onRate }: { rating: number; colors: AppColors; onRate: (star: number) => void }) {
  const { t } = useTranslation()
  return (
    <>
      {[1, 2, 3, 4, 5].map((star) => (
        <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('orders.rating_value', { count: star })} accessibilityState={{ selected: star === rating }} key={star} onPress={() => onRate(star)} style={styles.starButton}>
          <IconSymbol
            name={star <= rating ? 'star.fill' : 'star'}
            size={36}
            color={star <= rating ? '#FFD700' : colors.fontColorDisabled}
          />
        </TouchableOpacity>
      ))}
    </>
  )
}

function RatingStars({ rating, colors, onRate }: Pick<ReviewViewProps, 'rating' | 'colors'> & { onRate: (star: number) => void }) {
  const { t } = useTranslation()
  return (
    <View style={styles.starContainer}>
      <StarRow rating={rating} colors={colors} onRate={onRate} />
      <Text style={[styles.ratingText, { color: colors.fontColorDark }]}>
        {getRatingText(rating, t)}
      </Text>
    </View>
  )
}

function CommentTextInput({ colors, content, onContentChange }: Pick<ReviewViewProps, 'colors' | 'content' | 'onContentChange'>) {
  const { t } = useTranslation()
  return (
    <TextInput
      style={[styles.textInput, { color: colors.fontColorDark, borderColor: colors.border, backgroundColor: colors.background }]}
      multiline
      numberOfLines={6}
      placeholder={t('orders.review_content_placeholder')}
      accessibilityLabel={t('orders.review_content_title')}
      accessibilityHint={t('orders.review_content_placeholder')}
      placeholderTextColor={colors.fontColorDisabled}
      value={content}
      onChangeText={onContentChange}
      maxLength={500}
    />
  )
}

function CommentInputSection({ colors, content, onContentChange }: Pick<ReviewViewProps, 'colors' | 'content' | 'onContentChange'>) {
  const { t } = useTranslation()
  return (
    <View style={[styles.section, { backgroundColor: colors.background }]}>
      <Text style={[styles.sectionTitle, { color: colors.fontColorDark }]}>{t('orders.review_content_title')}</Text>
      <CommentTextInput colors={colors} content={content} onContentChange={onContentChange} />
      <Text style={[styles.charCount, { color: colors.fontColorDisabled }]}>
        {content.length}/500
      </Text>
    </View>
  )
}

function ReviewImageItem({ uri, colors, onRemove }: { uri: string; colors: AppColors; onRemove: () => void }) {
  const { t } = useTranslation()
  return (
    <View style={styles.imageItem}>
      <Image source={{ uri }} style={styles.previewImage} accessibilityLabel={t('orders.review_image')} />
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('orders.remove_review_image')} style={styles.removeBtn} onPress={onRemove}>
        <IconSymbol name="xmark.circle.fill" size={20} color="#fff" />
      </TouchableOpacity>
    </View>
  )
}

function AddReviewImageButton({ colors, onPress }: { colors: AppColors; onPress: () => void }) {
  const { t } = useTranslation()
  return (
    <TouchableOpacity accessibilityRole="button" accessibilityLabel={t('orders.add_image')}
      style={[styles.addImageBtn, { borderColor: colors.border }]}
      onPress={onPress}
    >
      <IconSymbol name="plus" size={24} color={colors.fontColorDisabled} />
      <Text style={[styles.addImageText, { color: colors.fontColorDisabled }]}>
        {t('orders.add_image')}
      </Text>
    </TouchableOpacity>
  )
}

function ImageUploadSection({ colors, images, onPickImage, onRemoveImage }: Pick<ReviewViewProps, 'colors' | 'images' | 'onPickImage' | 'onRemoveImage'>) {
  const { t } = useTranslation()
  return (
    <View style={[styles.section, { backgroundColor: colors.background }]}>
      <Text style={[styles.sectionTitle, { color: colors.fontColorDark }]}>{t('orders.review_upload_images_optional')}</Text>
      <View style={styles.imageGrid}>
        {images.map((uri, index) => (
          <ReviewImageItem key={index} uri={uri} colors={colors} onRemove={() => onRemoveImage(index)} />
        ))}
        {images.length < 5 && <AddReviewImageButton colors={colors} onPress={onPickImage} />}
      </View>
    </View>
  )
}

function SubmitBar({ colors, submitting, onSubmit }: Pick<ReviewViewProps, 'colors' | 'submitting' | 'onSubmit'>) {
  const { t } = useTranslation()
  return (
    <View style={[styles.footer, { backgroundColor: colors.background, borderTopColor: colors.border }]}>
      <TouchableOpacity accessibilityRole="button" accessibilityLabel={t("orders.review_submit")} accessibilityState={{ disabled: submitting, busy: submitting }}
        style={[styles.submitBtn, { backgroundColor: submitting ? colors.fontColorDisabled : colors.primary }]}
        onPress={onSubmit}
        disabled={submitting}
      >
        {submitting ? (
          <ActivityIndicator color="#fff" />
        ) : (
          <Text style={styles.submitBtnText}>{t('orders.review_submit')}</Text>
        )}
      </TouchableOpacity>
    </View>
  )
}

function ReviewView(props: ReviewViewProps) {
  const { colors } = props
  const { t } = useTranslation()
  return (
    <SafeAreaView style={[styles.container, { backgroundColor: colors.background }]}>
      <ReviewHeader colors={colors} onBack={props.onBack} />
      <ScrollView style={styles.content}>
        <ProductInfoSection productPic={props.productPic} productName={props.productName} colors={colors} />
        <View style={[styles.section, { backgroundColor: colors.background }]}>
          <Text style={[styles.sectionTitle, { color: colors.fontColorDark }]}>{t('orders.review_overall_rating')}</Text>
          <RatingStars rating={props.rating} colors={colors} onRate={props.onRate} />
        </View>
        <CommentInputSection {...props} />
        <ImageUploadSection {...props} />
      </ScrollView>
      <SubmitBar {...props} />
    </SafeAreaView>
  )
}

export default function ReviewScreen() {
  const controller = useReviewController()
  return <ReviewView {...controller} />
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingHorizontal: 12,
    paddingVertical: 12,
    borderBottomWidth: 1,
  },
  backBtn: { padding: 8 },
  headerTitle: {
    flex: 1,
    fontSize: 18,
    fontWeight: '600',
    textAlign: 'center',
    marginRight: 40,
  },
  headerRight: { width: 40 },
  content: { flex: 1 },
  productSection: {
    flexDirection: 'row',
    padding: 16,
    marginBottom: 10,
  },
  productImage: {
    width: 60,
    height: 60,
    borderRadius: 8,
  },
  productInfo: {
    flex: 1,
    marginLeft: 12,
    justifyContent: 'center',
  },
  productName: {
    fontSize: 14,
    lineHeight: 20,
  },
  section: {
    padding: 16,
    marginBottom: 10,
  },
  sectionTitle: {
    fontSize: 16,
    fontWeight: '600',
    marginBottom: 12,
  },
  starContainer: {
    flexDirection: 'row',
    alignItems: 'center',
  },
  starButton: {
    padding: 4,
  },
  ratingText: {
    fontSize: 14,
    marginLeft: 12,
  },
  textInput: {
    borderWidth: 1,
    borderRadius: 8,
    padding: 12,
    fontSize: 14,
    minHeight: 120,
    textAlignVertical: 'top',
  },
  charCount: {
    fontSize: 12,
    textAlign: 'right',
    marginTop: 8,
  },
  imageGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 12,
  },
  imageItem: {
    width: 100,
    height: 100,
    borderRadius: 8,
    overflow: 'hidden',
    position: 'relative',
  },
  previewImage: {
    width: '100%',
    height: '100%',
  },
  removeBtn: {
    position: 'absolute',
    top: 4,
    right: 4,
    backgroundColor: 'rgba(0,0,0,0.5)',
    borderRadius: 10,
  },
  addImageBtn: {
    width: 100,
    height: 100,
    borderRadius: 8,
    borderWidth: 1,
    borderStyle: 'dashed',
    justifyContent: 'center',
    alignItems: 'center',
  },
  addImageText: {
    fontSize: 12,
    marginTop: 4,
  },
  footer: {
    padding: 16,
    borderTopWidth: 1,
  },
  submitBtn: {
    paddingVertical: 14,
    borderRadius: 25,
    alignItems: 'center',
  },
  submitBtnText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
})
