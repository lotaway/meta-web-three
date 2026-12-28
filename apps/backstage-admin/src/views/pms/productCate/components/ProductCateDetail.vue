<script setup lang="ts">
import { ref, reactive, onMounted, onBeforeUnmount, computed } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { getProductCategoryListAPI, productCategoryCreateAPI, productCategoryUpdateByIdAPI, getProductCategoryByIdAPI } from '@/apis/productCate'
import { productAttributeCategoryListWithAttrAPI } from '@/apis/productAttrCate'
import { getProductAttrInfoByCateIdAPI } from '@/apis/productAttr'
import SingleUpload from '@/components/Upload/singleUpload.vue'
import type { PmsProductCategory } from '@/types/productCate'
import type { ElCascaderDataVo } from '@/types/common'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

// Get route object
const router = useRouter()
const route = useRoute()

// Define properties
const props = defineProps({
  // Whether in edit mode
  isEdit: {
    type: Boolean,
    default: false
  }
})

// Default product category
const defaultProductCate: PmsProductCategory = {
  description: '',
  icon: '',
  keywords: '',
  name: '',
  navStatus: 0,
  parentId: 0,
  productUnit: '',
  showStatus: 0,
  sort: 0
}
// Define category ID (used in edit mode)
const cateId = computed(() => {
  const routeId = route.query.id
  if (typeof routeId !== 'string' || !/^\\d+$/.test(routeId)) return null
  const id = Number(routeId)
  return Number.isSafeInteger(id) && id > 0 ? id : null
})
// Current product category
const productCate = ref<PmsProductCategory>(Object.assign({}, defaultProductCate))
// Selectable parent categories
const selectProductCateList = ref<PmsProductCategory[]>([])
// Set of product attribute IDs and category IDs (filter attributes)
const filterProductAttrList = ref<{ key: number, value: number[] }[]>([{ key: 0, value: [] }])
// Data in the filter-attribute cascade selector
const filterAttrs = ref<ElCascaderDataVo[]>([])
let parentListRequestId = 0
let attrListRequestId = 0
let disposed = false
// Get selectable parent category list
const getSelectProductCateList = async () => {
  if (disposed) return
  const requestId = ++parentListRequestId
  try {
    const res = await getProductCategoryListAPI(0, { pageSize: 100, pageNum: 1 })
    if (disposed || requestId !== parentListRequestId) return
    const categories = res.data.list.filter(item =>
      typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0
    )
    const noTopProductCate = { ...defaultProductCate, id: 0, name: t('product.noParentCategory') }
    selectProductCateList.value = [noTopProductCate, ...categories]
  } catch (error: unknown) {
    if (disposed || requestId !== parentListRequestId) return
    console.error('Failed to load parent product categories:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}
// Get product attribute category list
const getProductAttrCateList = async () => {
  if (disposed) return
  const requestId = ++attrListRequestId
  try {
    const res = await productAttributeCategoryListWithAttrAPI()
    if (disposed || requestId !== attrListRequestId) return
    filterAttrs.value = res.data.flatMap(item => {
      const id = item.id
      if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) return []
      const children = (item.productAttributeList ?? []).flatMap(attribute => {
        const attributeId = attribute.id
        return typeof attributeId === 'number' && Number.isSafeInteger(attributeId) && attributeId > 0
          ? [{ label: attribute.name, value: attributeId }]
          : []
      })
      return [{ label: item.name, value: id, children }]
    })
  } catch (error: unknown) {
    if (disposed || requestId !== attrListRequestId) return
    console.error('Failed to load product attribute categories:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

// Run after component mounts
onMounted(async () => {
  if (props.isEdit) {
    const id = cateId.value
    if (!id) {
      ElMessage.error(t('message.operationFailed'))
      router.back()
      return
    }
    try {
      const [categoryResponse, attrResponse] = await Promise.all([
        getProductCategoryByIdAPI(id),
        getProductAttrInfoByCateIdAPI(id)
      ])
      if (disposed) return
      productCate.value = categoryResponse.data
      filterProductAttrList.value = attrResponse.data.map((item, index) => ({
        key: Date.now() + index,
        value: [item.attributeCategoryId, item.attributeId]
      }))
    } catch (error: unknown) {
      if (!disposed) {
        console.error('Failed to load product category detail:', error)
        ElMessage.error(t('message.operationFailed'))
        router.back()
      }
      return
    }
  } else {
    productCate.value = { ...defaultProductCate }
  }
  await Promise.all([getSelectProductCateList(), getProductAttrCateList()])
})

onBeforeUnmount(() => {
  disposed = true
  parentListRequestId += 1
  attrListRequestId += 1
})

// Product category form ref
const productCateFrom = ref<FormInstance>()
// Product category form validation rules
const rules = reactive<FormRules<PmsProductCategory>>({
  name: [
    { required: true, message: t('product.validationCategoryNameRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('product.validationNameLength'), trigger: 'blur' }
  ]
})

// Get selected filter-attribute IDs
const getProductAttributeIdList = () => {
  return filterProductAttrList.value.flatMap(item => {
    const attributeId = item.value[1]
    return item.value.length === 2 && Number.isSafeInteger(attributeId) && attributeId > 0 ? [attributeId] : []
  })
}

const saveProductCate = async () => {
  productCate.value.productAttributeIdList = getProductAttributeIdList()
  if (props.isEdit) {
    const id = cateId.value
    if (!id) throw new Error(t('message.operationFailed'))
    await productCategoryUpdateByIdAPI(id, productCate.value)
    return t('message.modifySuccess')
  }
  await productCategoryCreateAPI(productCate.value)
  productCateFrom.value?.resetFields()
  resetForm()
  return t('message.createSuccess')
}

// Submit form
const onSubmit = async () => {
  if (!productCateFrom.value) return
  const valid = await productCateFrom.value.validate().catch(() => false)
  if (!valid) {
    ElMessage.error(t('product.validationFailed'))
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
    console.error('Failed to confirm product category submission:', error)
    ElMessage.error(t('message.operationFailed'))
    return
  }
  try {
    ElMessage({ message: await saveProductCate(), type: 'success', duration: 1000 })
    if (props.isEdit) router.back()
  } catch (error: unknown) {
    console.error('Failed to save product category:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

// Reset form
const resetForm = () => {
  if (productCateFrom.value) {
    productCateFrom.value.resetFields()
    productCate.value = Object.assign({}, defaultProductCate)
    getSelectProductCateList()
    filterProductAttrList.value = [{ key: 0, value: [] }]
  }
}

// Delete filter attribute
const removeFilterAttr = (filterProductAttr: { key: number, value: number[] }) => {
  if (filterProductAttrList.value.length === 1) {
    ElMessage({
      message: t('product.validationAtLeastOneFilter'),
      type: 'warning',
      duration: 1000
    })
    return
  }
  const index = filterProductAttrList.value.indexOf(filterProductAttr)
  if (index !== -1) {
    filterProductAttrList.value.splice(index, 1)
  }
}

// Add filter attribute
const handleAddFilterAttr = () => {
  if (filterProductAttrList.value.length === 3) {
    ElMessage({
      message: t('product.validationAtMostThreeFilters'),
      type: 'warning',
      duration: 1000
    })
    return
  }
  filterProductAttrList.value.push({
    value: [],
    key: Date.now()
  })
}

// Filters
const filterLabelFilter = (index: number) => {
  if (index === 0) {
    return t('product.filterAttributeLabel')
  } else {
    return ''
  }
}
</script>

<template>
  <el-card class="form-container" shadow="never">
    <el-form ref="productCateFrom" :model="productCate" :rules="rules" label-width="150px">
      <el-form-item :label="t('product.categoryName')" prop="name">
        <el-input v-model="productCate.name"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.parentCategory')">
        <el-select v-model="productCate.parentId" :placeholder="t('product.selectCategory')">
          <el-option v-for="item in selectProductCateList" :key="item.id" :label="item.name" :value="item.id!">
          </el-option>
        </el-select>
      </el-form-item>
      <el-form-item :label="t('product.quantityUnit')">
        <el-input v-model="productCate.productUnit"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.sort')">
        <el-input v-model="productCate.sort"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.isDisplay')">
        <el-radio-group v-model="productCate.showStatus">
          <el-radio :label="1">{{ t('role.page.yes') }}</el-radio>
          <el-radio :label="0">{{ t('role.page.no') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <el-form-item :label="t('product.showInNav')">
        <el-radio-group v-model="productCate.navStatus">
          <el-radio :label="1">{{ t('role.page.yes') }}</el-radio>
          <el-radio :label="0">{{ t('role.page.no') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <el-form-item :label="t('product.categoryIcon')">
        <single-upload v-model="productCate.icon"></single-upload>
      </el-form-item>
      <el-form-item v-for="(filterProductAttr, index) in filterProductAttrList" :label="filterLabelFilter(index)"
        :key="filterProductAttr.key">
        <el-cascader clearable v-model="filterProductAttr.value" :options="filterAttrs">
        </el-cascader>
        <el-button style="margin-left: 20px" @click.prevent="removeFilterAttr(filterProductAttr)">{{ t('common.delete') }}</el-button>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="handleAddFilterAttr()">{{ t('product.create') }}</el-button>
      </el-form-item>
      <el-form-item :label="t('product.keyword')">
        <el-input v-model="productCate.keywords"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.categoryDesc')">
        <el-input type="textarea" :autosize="true" v-model="productCate.description"></el-input>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="onSubmit()">{{ t('common.submit') }}</el-button>
        <el-button v-if="!props.isEdit" @click="resetForm()">{{ t('common.reset') }}</el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style scoped></style>
