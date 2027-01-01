<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount, provide } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import ProductInfoDetail from './ProductInfoDetail.vue'
import ProductSaleDetail from './ProductSaleDetail.vue'
import ProductAttrDetail from './ProductAttrDetail.vue'
import ProductRelationDetail from './ProductRelationDetail.vue'
import { productCreateAPI, getPruductUpdateInfoAPI, productUpdateByIdAPI } from '@/apis/product'
import type { PmsProductParam } from '@/types/product'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const route = useRoute()
const router = useRouter()

const props = defineProps({
  isEdit: {
    type: Boolean,
    default: false
  }
})

const defaultProductParam: PmsProductParam = {
  albumPics: '',
  brandName: '',
  deleteStatus: 0,
  description: '',
  detailDesc: '',
  detailHtml: '',
  detailMobileHtml: '',
  detailTitle: '',
  feightTemplateId: 0,
  flashPromotionCount: 0,
  flashPromotionId: 0,
  flashPromotionPrice: 0,
  flashPromotionSort: 0,
  giftPoint: 0,
  giftGrowth: 0,
  keywords: '',
  lowStock: 0,
  name: '',
  newStatus: 0,
  note: '',
  originalPrice: 0,
  pic: '',
  memberPriceList: [],
  productFullReductionList: [{ fullPrice: 0, reducePrice: 0 }],
  productLadderList: [{ count: 0, discount: 0, price: 0 }],
  previewStatus: 0,
  price: 0,
  productAttributeValueList: [],
  skuStockList: [],
  subjectProductRelationList: [],
  prefrenceAreaProductRelationList: [],
  productCategoryName: '',
  productSn: '',
  promotionEndTime: '',
  promotionPerLimit: 0,
  promotionStartTime: '',
  promotionType: 0,
  publishStatus: 0,
  recommandStatus: 0,
  sale: 0,
  serviceIds: '',
  sort: 0,
  stock: 0,
  subTitle: '',
  unit: '',
  usePointLimit: 0,
  verifyStatus: 0,
  weight: 0
}
const active = ref(0)
const showStatus = ref([true, false, false, false])
const createDefaultProductParam = (): PmsProductParam => ({
  ...defaultProductParam,
  memberPriceList: [],
  productFullReductionList: [{ fullPrice: 0, reducePrice: 0 }],
  productLadderList: [{ count: 0, discount: 0, price: 0 }],
  productAttributeValueList: [],
  skuStockList: [],
  subjectProductRelationList: [],
  prefrenceAreaProductRelationList: []
})
const productParam = ref<PmsProductParam>(createDefaultProductParam())
const saving = ref(false)
const loading = ref(false)
let disposed = false
provide('product-key', productParam)

const resolveProductId = () => {
  const value = route.query.id
  if (typeof value !== 'string' || !/^\d+$/.test(value)) return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
}

const handleProductLoadError = async (error: unknown) => {
  if (disposed) return
  console.error('Failed to load product details:', error)
  ElMessage.error(t('message.operationFailed'))
  await router.replace('/pms/product')
}

const loadProduct = async () => {
  if (!props.isEdit) return
  const id = resolveProductId()
  if (id == null) {
    ElMessage.error(t('message.operationFailed'))
    await router.replace('/pms/product')
    return
  }
  loading.value = true
  try {
    const response = await getPruductUpdateInfoAPI(id)
    if (!disposed) productParam.value = response.data
  } catch (error: unknown) {
    await handleProductLoadError(error)
  } finally {
    if (!disposed) loading.value = false
  }
}

onMounted(() => {
  void loadProduct()
})

onBeforeUnmount(() => {
  disposed = true
})

const hideAll = () => {
  showStatus.value.fill(false)
}

const prevStep = () => {
  if (active.value > 0 && active.value < showStatus.value.length) {
    active.value--
    hideAll()
    showStatus.value[active.value] = true
  }
}

const nextStep = () => {
  if (active.value < showStatus.value.length - 1) {
    active.value++
    hideAll()
    showStatus.value[active.value] = true
  }
}

const saveProduct = async (isEdit: boolean) => {
  if (isEdit) {
    const id = resolveProductId()
    if (id == null) throw new Error(t('message.operationFailed'))
    await productUpdateByIdAPI(id, productParam.value)
    return
  }
  await productCreateAPI(productParam.value)
}

const confirmProductSubmission = async () => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmSubmitProduct'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    return true
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm product submission:', error)
      ElMessage.error(t('message.operationFailed'))
    }
    return false
  }
}

const finishCommit = async (isEdit: boolean) => {
  if (saving.value) return
  saving.value = true
  try {
    if (!(await confirmProductSubmission())) return
    await saveProduct(isEdit)
    ElMessage.success(t('message.operationSuccess'))
    if (isEdit) await router.back()
    else await router.push('/pms/product')
  } catch (error: unknown) {
    console.error('Failed to save product:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    saving.value = false
  }
}

</script>

<template>
  <el-card class="form-container" shadow="never" v-loading="loading || saving">
    <el-steps :active="active" finish-status="success" align-center>
      <el-step :title="t('product.fillInfo')"></el-step>
      <el-step :title="t('product.fillPromotion')"></el-step>
      <el-step :title="t('product.fillAttrs')"></el-step>
      <el-step :title="t('product.selectRelation')"></el-step>
    </el-steps>
    <product-info-detail v-show="showStatus[0]" :is-edit="isEdit" @next-step="nextStep">
    </product-info-detail>
    <product-sale-detail v-show="showStatus[1]" :is-edit="isEdit" @next-step="nextStep" @prev-step="prevStep">
    </product-sale-detail>
    <product-attr-detail v-show="showStatus[2]" v-model="productParam" :is-edit="isEdit" @next-step="nextStep"
      @prev-step="prevStep">
    </product-attr-detail>
    <product-relation-detail v-show="showStatus[3]" v-model="productParam" :is-edit="isEdit" @prev-step="prevStep"
      @finish-commit="finishCommit">
    </product-relation-detail>
  </el-card>
</template>

<style>
.form-container {
  width: 100%;
  max-width: 960px;
}

.form-inner-container {
  width: 100%;
  max-width: 800px;
}
</style>
