<script lang="ts" setup>
import { ref, reactive, onMounted, onBeforeUnmount, computed } from 'vue'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { couponCreateAPI, getCouponByIdAPI, couponUpdateByIdAPI } from '@/apis/coupon'
import { getProductListAPI } from '@/apis/product'
import { getProductCategoryListWithChildrenAPI } from '@/apis/productCate'
import { useRoute, useRouter } from 'vue-router'
import type { CouponProductCateRelationVo, CouponSelectProductOptionVo, SmsCouponExt } from '@/types/coupon'
import type { ElCascaderDataVo } from '@/types/common'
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

const defaultCoupon: SmsCouponExt = {
  type: 0,
  name: '',
  platform: 0,
  amount: 0,
  perLimit: 1,
  useType: 0,
  productRelationList: [],
  productCategoryRelationList: []
}

const couponTypeOptions = computed(() => [
  { label: t('promotion.couponType0'), value: 0 },
  { label: t('promotion.couponType1'), value: 1 },
  { label: t('promotion.couponType2'), value: 2 },
  { label: t('promotion.couponType3'), value: 3 }
])

const couponPlatformOptions = computed(() => [
  { label: t('promotion.platformAll'), value: 0 },
  { label: t('promotion.platformMobile'), value: 1 },
  { label: t('promotion.platformPC'), value: 2 }
])
const coupon = ref<SmsCouponExt>({ ...defaultCoupon })
const couponId = computed(() => {
  const value = route.query.id
  if (typeof value !== 'string' || !/^\d+$/.test(value)) return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
let disposed = false
let categoryRequestId = 0
let productRequestId = 0
const productCateOptions = ref<ElCascaderDataVo[]>([])
const selectProductCate = ref<number[]>([])
const mapProductCategoryOptions = (items: Awaited<ReturnType<typeof getProductCategoryListWithChildrenAPI>>['data']) => items.flatMap(item => {
  const id = item.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return []
  const children = (item.children ?? []).flatMap(child => {
    const childId = child.id
    return typeof childId === 'number' && Number.isSafeInteger(childId) && childId > 0
      ? [{ label: child.name, value: childId }]
      : []
  })
  return [{ label: item.name, value: id, children }]
})

const getProductCateList = async () => {
  const requestId = ++categoryRequestId
  try {
    const response = await getProductCategoryListWithChildrenAPI()
    if (!disposed && requestId === categoryRequestId) productCateOptions.value = mapProductCategoryOptions(response.data)
  } catch (error: unknown) {
    if (disposed || requestId !== categoryRequestId) return
    console.error('Failed to load product category list:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const loadCouponDetail = async (id: number) => {
  const response = await getCouponByIdAPI(id)
  if (disposed) return
  coupon.value = {
    ...defaultCoupon,
    ...response.data,
    productRelationList: response.data.productRelationList ?? [],
    productCategoryRelationList: response.data.productCategoryRelationList ?? []
  }
}

const handleCouponLoadError = (error: unknown) => {
  if (disposed) return
  console.error('Failed to load coupon detail:', error)
  ElMessage.error(t('message.operationFailed'))
  router.back()
}

onMounted(async () => {
  if (props.isEdit) {
    const id = couponId.value
    if (!id) {
      ElMessage.error(t('message.operationFailed'))
      router.back()
      return
    }
    try {
      await loadCouponDetail(id)
    } catch (error: unknown) {
      handleCouponLoadError(error)
      return
    }
  }
  await getProductCateList()
})

onBeforeUnmount(() => {
  disposed = true
  categoryRequestId += 1
  productRequestId += 1
})

const selectProductLoading = ref(false)
const selectProductOptions = ref<CouponSelectProductOptionVo[]>([])
const selectProduct = ref<number>()


const couponFrom = ref<FormInstance>()
const rules = reactive<FormRules>({
  name: [
    { required: true, message: t('coupon.nameRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('coupon.validationNameLength'), trigger: 'blur' }
  ],
  publishCount: [
    { type: 'number', required: true, message: t('coupon.positiveIntOnly'), trigger: 'blur' }
  ],
  amount: [
    { type: 'number', required: true, message: t('coupon.valueNumeric'), trigger: 'blur' }
  ],
  minPoint: [
    { type: 'number', required: true, message: t('promotion.positiveIntOnly'), trigger: 'blur' }
  ]
})

const showSubmitMessage = (message: string, type: 'success' | 'error') => {
  ElMessage({ message, type, duration: 1000 })
}

const finishCouponSubmit = (message: string) => {
  couponFrom.value?.resetFields()
  showSubmitMessage(message, 'success')
  router.back()
}

const updateCoupon = async () => {
  try {
    const id = couponId.value
    if (!id) throw new Error(t('message.operationFailed'))
    await couponUpdateByIdAPI(id, coupon.value)
    finishCouponSubmit(t('promotion.updateSuccess'))
  } catch (error: unknown) {
    console.error('Failed to update coupon:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const createCoupon = async () => {
  try {
    await couponCreateAPI(coupon.value)
    finishCouponSubmit(t('promotion.addSuccess'))
  } catch (error: unknown) {
    console.error('Failed to create coupon:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const submitCoupon = async () => {
  if (props.isEdit) {
    await updateCoupon()
  } else {
    await createCoupon()
  }
}

const validateCouponForm = async () => {
  if (!couponFrom.value) return false
  const isValid = await couponFrom.value.validate().catch(() => false)
  if (!isValid) showSubmitMessage(t('coupon.validationFailed'), 'error')
  return isValid
}

const confirmCouponSubmission = async () => {
  try {
    await ElMessageBox.confirm(t('dialog.confirmSubmit'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    return true
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return false
    console.error('Failed to confirm coupon submission:', error)
    ElMessage.error(t('message.operationFailed'))
    return false
  }
}

const onSubmit = async () => {
  if (!(await validateCouponForm()) || !(await confirmCouponSubmission())) return
  await submitCoupon()
}

const resetForm = () => {
  if (couponFrom.value) {
    couponFrom.value.resetFields()
  }
  coupon.value = Object.assign({}, defaultCoupon)
}

const mapProductOptions = (items: Awaited<ReturnType<typeof getProductListAPI>>['data']['list']) => items.flatMap(item => {
  const id = item.id
  return typeof id === 'number' && Number.isSafeInteger(id) && id > 0
    ? [{ productId: id, productName: item.name, productSn: item.productSn }]
    : []
})

const searchProductMethod = async (query: string) => {
  const requestId = ++productRequestId
  if (!query.trim()) {
    selectProductOptions.value = []
    selectProductLoading.value = false
    return
  }
  selectProductLoading.value = true
  try {
    const response = await getProductListAPI({ pageNum: 1, pageSize: 10, keyword: query })
    if (!disposed && requestId === productRequestId) selectProductOptions.value = mapProductOptions(response.data.list)
  } catch (error: unknown) {
    if (!disposed && requestId === productRequestId) {
      console.error('Failed to search products:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === productRequestId) selectProductLoading.value = false
  }
}

const handleAddProductRelation = () => {
  const productId = selectProduct.value
  if (typeof productId !== 'number' || !Number.isSafeInteger(productId) || productId <= 0) {
    ElMessage.warning(t('coupon.selectProductFirst'))
    return
  }
  const product = getProductById(productId)
  if (!product) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  coupon.value.productRelationList = [...(coupon.value.productRelationList ?? []), product]
  selectProduct.value = undefined
}

const handleDeleteProductRelation = (index: number) => {
  coupon.value.productRelationList = (coupon.value.productRelationList ?? []).filter((_, itemIndex) => itemIndex !== index)
}

const handleAddProductCategoryRelation = () => {
  const ids = selectProductCate.value
  if (ids.length !== 2 || ids.some(id => !Number.isSafeInteger(id) || id <= 0)) {
    ElMessage.warning(t('coupon.selectCategoryFirst'))
    return
  }
  const relation = getProductCateByIds(ids)
  if (!relation) {
    ElMessage.error(t('message.operationFailed'))
    return
  }
  coupon.value.productCategoryRelationList = [...(coupon.value.productCategoryRelationList ?? []), relation]
  selectProductCate.value = []
}

const handleDeleteProductCateRelation = (index: number) => {
  coupon.value.productCategoryRelationList = (coupon.value.productCategoryRelationList ?? []).filter((_, itemIndex) => itemIndex !== index)
}

const getProductById = (id: number) => {
  return selectProductOptions.value.find(item => item.productId === id)
}

const getProductCateByIds = (ids: number[]): CouponProductCateRelationVo | null => {
  const findParentCate = productCateOptions.value.find(item => item.value === ids[0])
  const findCate = findParentCate?.children?.find(item => item.value === ids[1])
  if (!findParentCate || !findCate) return null
  return { productCategoryId: ids[1], productCategoryName: findCate.label, parentCategoryName: findParentCate.label }
}
</script>

<template>
  <el-card class="form-container" shadow="never">
    <el-form :model="coupon" :rules="rules" ref="couponFrom" label-width="150px">
      <el-form-item :label="t('promotion.couponType')">
        <el-select v-model="coupon.type">
          <el-option v-for="type in couponTypeOptions" :key="type.value" :label="type.label" :value="type.value">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('promotion.couponName')" prop="name">
        <el-input v-model="coupon.name" class="input-width"></el-input>
      </el-form-item>
      <el-form-item :label="t('promotion.platform')">
        <el-select v-model="coupon.platform">
          <el-option v-for="item in couponPlatformOptions" :key="item.value" :label="item.label" :value="item.value">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('promotion.totalIssue')" prop="publishCount">
        <el-input v-model.number="coupon.publishCount" :placeholder="t('promotion.positiveIntOnly')" class="input-width"></el-input>
      </el-form-item>
      <el-form-item :label="t('promotion.denomination')" prop="amount">
        <el-input v-model.number="coupon.amount" :placeholder="t('promotion.valueNumeric')" class="input-width">
          <template #append>{{ t('promotion.yuan') }}</template>
        </el-input>
      </el-form-item>
      <el-form-item  :label="t('promotion.perLimit')">
        <el-input v-model.number="coupon.perLimit"  :placeholder="t('promotion.positiveIntOnly')" class="input-width">
          <template #append>{{ t('promotion.sheet') }}</template>
        </el-input>
      </el-form-item>
      <el-form-item  :label="t('promotion.minPoint')" prop="minPoint">
        <el-input v-model.number="coupon.minPoint" placeholder="只能输入正整数" class="input-width">
          <template #prepend>{{ t('promotion.spend') }}</template>
          <template #append>{{ t('promotion.yuanOff') }}</template>
        </el-input>
      </el-form-item>
      <el-form-item  :label="t('promotion.claimDate')" prop="enableTime">
        <el-date-picker type="date"  :placeholder="t('promotion.selectDate')" v-model="coupon.enableTime" class="input-width"></el-date-picker>
      </el-form-item>
      <el-form-item  :label="t('promotion.validity')">
        <el-date-picker type="date" placeholder="选择日期" v-model="coupon.startTime" style="width: 150px"></el-date-picker>
        <span style="margin-left: 20px;margin-right: 20px">{{ t('promotion.to') }}</span>
        <el-date-picker type="date" placeholder="选择日期" v-model="coupon.endTime" style="width: 150px"></el-date-picker>
      </el-form-item>
      <el-form-item  :label="t('promotion.applicableProducts')">
        <el-radio-group v-model="coupon.useType">
          <el-radio-button :label="0">{{ t('promotion.useTypeAll') }}</el-radio-button>
          <el-radio-button :label="1">{{ t('promotion.useTypeCategory') }}</el-radio-button>
          <el-radio-button :label="2">{{ t('promotion.useTypeProduct') }}</el-radio-button>
        </el-radio-group>
      </el-form-item>
      <el-form-item v-show="coupon.useType === 1">
        <el-cascader clearable  :placeholder="t('promotion.selectCategory')" v-model="selectProductCate" :options="productCateOptions">
        </el-cascader>
        <el-button @click="handleAddProductCategoryRelation()">{{ t('common.add') }}</el-button>
        <el-table ref="productCateRelationTable" :data="coupon.productCategoryRelationList"
          style="width: 100%;margin-top: 20px" border>
          <el-table-column :label="t('promotion.categoryName')" align="center">
            <template #default="scope">{{ scope.row.parentCategoryName }}>{{ scope.row.productCategoryName }}</template>
          </el-table-column>
          <el-table-column :label="t('common.actions')" align="center" width="100">
            <template #default="scope">
              <el-button size="small" type="primary" link @click="handleDeleteProductCateRelation(scope.$index)">{{ t('common.delete') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form-item>
      <el-form-item v-show="coupon.useType === 2">
        <el-select v-model="selectProduct" filterable remote reserve-keyword  :placeholder="t('promotion.productSearchPlaceholder')"
          :remote-method="searchProductMethod" :loading="selectProductLoading" style="width: 300px;">
          <el-option v-for="item in selectProductOptions" :key="item.productId" :label="item.productName"
            :value="item.productId!">
            <template #default>
              <span style="float: left">{{ item.productName }}</span>
              <span style="float: right; color: #8492a6; font-size: 13px">NO.{{ item.productSn }}</span>
            </template>
          </el-option>
        </el-select>
        <el-button @click="handleAddProductRelation()">{{ t('common.add') }}</el-button>
        <el-table ref="productRelationTable" :data="coupon.productRelationList" style="width: 100%;margin-top: 20px"
          border>
          <el-table-column :label="t('promotion.productName')" align="center">
            <template #default="scope">{{ scope.row.productName }}</template>
          </el-table-column>
          <el-table-column :label="t('promotion.productCode')" align="center" width="120">
            <template #default="scope">NO.{{ scope.row.productSn }}</template>
          </el-table-column>
          <el-table-column label="操作" align="center" width="100">
            <template #default="scope">
              <el-button size="small" type="primary" link @click="handleDeleteProductRelation(scope.$index)">{{ t('common.delete') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form-item>
      <el-form-item  :label="t('promotion.note')">
        <el-input class="input-width" type="textarea" :rows="5"  :placeholder="t('promotion.contentPlaceholder')" v-model="coupon.note">
        </el-input>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="onSubmit()">{{ t('common.submit') }}</el-button>
        <el-button v-if="!isEdit" @click="resetForm()">{{ t('common.reset') }}</el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style scoped>
.input-width {
  width: 60%;
}
</style>
