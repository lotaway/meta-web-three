<script lang="ts" setup>
import { ref, reactive, onMounted, onBeforeUnmount, computed } from 'vue'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { couponCreateAPI, getCouponByIdAPI, couponUpdateByIdAPI } from '@/apis/coupon'
import { getProductListAPI } from '@/apis/product'
import { getProductCategoryListWithChildrenAPI } from '@/apis/productCate'
import { useRoute, useRouter } from 'vue-router'
import type { CouponProductCateRelationVo, CouponSelectProductOptionVo, SmsCouponExt } from '@/types/coupon'
import { couponPlatforms, couponTypes } from '@/utils/constant'
import type { ElCascaderDataVo } from '@/types/common'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

// Get route
const route = useRoute()
const router = useRouter()

// Define properties
const props = defineProps({
  isEdit: {
    type: Boolean,
    default: false
  }
})

// Default coupon, used when creating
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
// Current coupon object
const coupon = ref<SmsCouponExt>({ ...defaultCoupon })
const couponId = computed(() => {
  const value = route.query.id
  if (typeof value !== 'string' || !/^\\d+$/.test(value)) return null
  const id = Number(value)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
let disposed = false
let categoryRequestId = 0
let productRequestId = 0
// Product category info when usage type is "specific category"
const productCateOptions = ref<ElCascaderDataVo[]>([])
// Selected category IDs when coupon type is "specific category" ([parent, child])
const selectProductCate = ref<number[]>([])
// Get category list
const getProductCateList = async () => {
  const requestId = ++categoryRequestId
  try {
    const res = await getProductCategoryListWithChildrenAPI()
    if (disposed || requestId !== categoryRequestId) return
    productCateOptions.value = res.data.flatMap(item => {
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
  } catch (error: unknown) {
    if (disposed || requestId !== categoryRequestId) return
    console.error('Failed to load product category list:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

// Initialize data
onMounted(async () => {
  if (props.isEdit) {
    const id = couponId.value
    if (!id) {
      ElMessage.error(t('message.operationFailed'))
      router.back()
      return
    }
    try {
      const response = await getCouponByIdAPI(id)
      if (disposed) return
      coupon.value = {
        ...defaultCoupon,
        ...response.data,
        productRelationList: response.data.productRelationList ?? [],
        productCategoryRelationList: response.data.productCategoryRelationList ?? []
      }
    } catch (error: unknown) {
      if (!disposed) {
        console.error('Failed to load coupon detail:', error)
        ElMessage.error(t('message.operationFailed'))
        router.back()
      }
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

// Table loading state when coupon type is "specific product"
const selectProductLoading = ref(false)
// Product options in the table when coupon type is "specific product"
const selectProductOptions = ref<CouponSelectProductOptionVo[]>([])
// Currently selected associated product ID when coupon type is "specific product"
const selectProduct = ref<number>()


// Form ref
const couponFrom = ref<FormInstance>()
// Form validation rules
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
    { type: 'number', required: true, message: '只能输入正整数', trigger: 'blur' }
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
    finishCouponSubmit('修改成功')
  } catch (error: unknown) {
    console.error('Failed to update coupon:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const createCoupon = async () => {
  try {
    await couponCreateAPI(coupon.value)
    finishCouponSubmit('提交成功')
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

// Submit form
const onSubmit = async () => {
  if (!couponFrom.value) return
  const isValid = await couponFrom.value.validate().catch(() => false)
  if (!isValid) {
    showSubmitMessage(t('coupon.validationFailed'), 'error')
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmSubmit'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to confirm coupon submission:', error)
    ElMessage.error(t('message.operationFailed'))
    return
  }
  await submitCoupon()
}

// Reset form
const resetForm = () => {
  if (couponFrom.value) {
    couponFrom.value.resetFields()
  }
  coupon.value = Object.assign({}, defaultCoupon)
}

// Search products method
const searchProductMethod = async (query: string) => {
  const requestId = ++productRequestId
  if (!query.trim()) {
    selectProductOptions.value = []
    selectProductLoading.value = false
    return
  }
  selectProductLoading.value = true
  try {
    const res = await getProductListAPI({ pageNum: 1, pageSize: 10, keyword: query })
    if (disposed || requestId !== productRequestId) return
    selectProductOptions.value = res.data.list.flatMap(item => {
      const id = item.id
      return typeof id === 'number' && Number.isSafeInteger(id) && id > 0
        ? [{ productId: id, productName: item.name, productSn: item.productSn }]
        : []
    })
  } catch (error: unknown) {
    if (!disposed && requestId === productRequestId) {
      console.error('Failed to search products:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === productRequestId) selectProductLoading.value = false
  }
}

// Add product association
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

// Delete product association
const handleDeleteProductRelation = (index: number) => {
  coupon.value.productRelationList = (coupon.value.productRelationList ?? []).filter((_, itemIndex) => itemIndex !== index)
}

// Add category association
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

// Delete category association
const handleDeleteProductCateRelation = (index: number) => {
  coupon.value.productCategoryRelationList = (coupon.value.productCategoryRelationList ?? []).filter((_, itemIndex) => itemIndex !== index)
}

// Get associated product by ID
const getProductById = (id: number) => {
  return selectProductOptions.value.find(item => item.productId === id)
}

// Get product categories by IDs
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
          <el-option v-for="type in couponTypes" :key="type.value" :label="type.label" :value="type.value">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('promotion.couponName')" prop="name">
        <el-input v-model="coupon.name" class="input-width"></el-input>
      </el-form-item>
      <el-form-item :label="t('promotion.platform')">
        <el-select v-model="coupon.platform">
          <el-option v-for="item in couponPlatforms" :key="item.value" :label="item.label" :value="item.value">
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
      <el-form-item label="每人限领：">
        <el-input v-model="coupon.perLimit" placeholder="只能输入正整数" class="input-width">
          <template #append>{{ t('promotion.sheet') }}</template>
        </el-input>
      </el-form-item>
      <el-form-item label="使用门槛：" prop="minPoint">
        <el-input v-model.number="coupon.minPoint" placeholder="只能输入正整数" class="input-width">
          <template #prepend>{{ t('promotion.spend') }}</template>
          <template #append>{{ t('promotion.yuanOff') }}</template>
        </el-input>
      </el-form-item>
      <el-form-item label="领取日期：" prop="enableTime">
        <el-date-picker type="date" placeholder="选择日期" v-model="coupon.enableTime" class="input-width"></el-date-picker>
      </el-form-item>
      <el-form-item label="有效期：">
        <el-date-picker type="date" placeholder="选择日期" v-model="coupon.startTime" style="width: 150px"></el-date-picker>
        <span style="margin-left: 20px;margin-right: 20px">至</span>
        <el-date-picker type="date" placeholder="选择日期" v-model="coupon.endTime" style="width: 150px"></el-date-picker>
      </el-form-item>
      <el-form-item label="可使用商品：">
        <el-radio-group v-model="coupon.useType">
          <el-radio-button :label="0">全场通用</el-radio-button>
          <el-radio-button :label="1">指定分类</el-radio-button>
          <el-radio-button :label="2">指定商品</el-radio-button>
        </el-radio-group>
      </el-form-item>
      <el-form-item v-show="coupon.useType === 1">
        <el-cascader clearable placeholder="请选择分类名称" v-model="selectProductCate" :options="productCateOptions">
        </el-cascader>
        <el-button @click="handleAddProductCategoryRelation()">添加</el-button>
        <el-table ref="productCateRelationTable" :data="coupon.productCategoryRelationList"
          style="width: 100%;margin-top: 20px" border>
          <el-table-column label="分类名称" align="center">
            <template #default="scope">{{ scope.row.parentCategoryName }}>{{ scope.row.productCategoryName }}</template>
          </el-table-column>
          <el-table-column label="操作" align="center" width="100">
            <template #default="scope">
              <el-button size="small" type="primary" link @click="handleDeleteProductCateRelation(scope.$index)">{{ t('common.delete') }}
              </el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-form-item>
      <el-form-item v-show="coupon.useType === 2">
        <el-select v-model="selectProduct" filterable remote reserve-keyword placeholder="商品名称/商品货号"
          :remote-method="searchProductMethod" :loading="selectProductLoading" style="width: 300px;">
          <el-option v-for="item in selectProductOptions" :key="item.productId" :label="item.productName"
            :value="item.productId!">
            <template #default>
              <span style="float: left">{{ item.productName }}</span>
              <span style="float: right; color: #8492a6; font-size: 13px">NO.{{ item.productSn }}</span>
            </template>
          </el-option>
        </el-select>
        <el-button @click="handleAddProductRelation()">添加</el-button>
        <el-table ref="productRelationTable" :data="coupon.productRelationList" style="width: 100%;margin-top: 20px"
          border>
          <el-table-column label="商品名称" align="center">
            <template #default="scope">{{ scope.row.productName }}</template>
          </el-table-column>
          <el-table-column label="货号" align="center" width="120">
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
      <el-form-item label="备注：">
        <el-input class="input-width" type="textarea" :rows="5" placeholder="请输入内容" v-model="coupon.note">
        </el-input>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="onSubmit()">提交</el-button>
        <el-button v-if="!isEdit" @click="resetForm()">重置</el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style scoped>
.input-width {
  width: 60%;
}
</style>
