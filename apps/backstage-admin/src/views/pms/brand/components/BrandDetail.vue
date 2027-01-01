<script lang="ts" setup>
import { ref, reactive, onMounted, computed } from 'vue'
import { createBrandAPI, getBrandAPI, updateBrandAPI } from '@/apis/brand'
import SingleUpload from '@/components/Upload/singleUpload.vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import type { PmsBrand } from '@/types/brand'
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
const brandId = computed(() => Number(route.query.id))
const defaultBrand: PmsBrand = {
  bigPic: '',
  brandStory: '',
  factoryStatus: 0,
  firstLetter: '',
  logo: '',
  name: '',
  showStatus: 0,
  sort: 0
}
const brand = ref<PmsBrand>(Object.assign({}, defaultBrand))
const brandFromRef = ref<FormInstance>()
const submitLoading = ref(false)
const rules = computed<FormRules>(() => ({
  name: [
    { required: true, message: t('pms.brand.nameRequired'), trigger: 'blur' },
    { min: 2, max: 140, message: t('pms.brand.nameLength'), trigger: 'blur' }
  ],
  logo: [
    { required: true, message: t('pms.brand.logoRequired'), trigger: 'blur' }
  ],
  sort: [
    { type: 'number', message: t('pms.brand.sortNumber') }
  ],
}))
onMounted(async () => {
  if (!props.isEdit) {
    brand.value = Object.assign({}, defaultBrand)
    return
  }
  if (!Number.isSafeInteger(brandId.value) || brandId.value <= 0) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  try {
    const res = await getBrandAPI(brandId.value)
    brand.value = res.data
  } catch (error: unknown) {
    console.error('Failed to load brand:', error)
    ElMessage.error(t('message.operationFailed'))
    router.back()
  }
})

const showValidationError = () => {
  ElMessage({
    message: t('pms.brand.validationFailed'),
    type: 'error',
    duration: 1000
  })
}

const confirmBrandSubmit = async () => {
  await ElMessageBox.confirm(t('dialog.confirmSubmit'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const submitBrandUpdate = async () => {
  if (!Number.isSafeInteger(brandId.value) || brandId.value <= 0) {
    ElMessage.warning(t('message.operationFailed'))
    return
  }
  await updateBrandAPI(brandId.value, brand.value)
  brandFromRef.value?.resetFields()
  ElMessage.success(t('pms.brand.modifySuccess'))
  router.back()
}

const submitBrandCreate = async () => {
  await createBrandAPI(brand.value)
  brandFromRef.value?.resetFields()
  brand.value = Object.assign({}, defaultBrand)
  ElMessage.success(t('pms.brand.createSuccess'))
}
const validateBrandForm = async () => {
  if (!brandFromRef.value) return false
  try {
    await brandFromRef.value.validate()
    return true
  } catch {
    showValidationError()
    return false
  }
}

const confirmBrandSubmitSafely = async () => {
  try {
    await confirmBrandSubmit()
    return true
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return false
    console.error('Failed to confirm brand submission:', error)
    ElMessage.error(t('message.operationFailed'))
    return false
  }
}

const saveBrand = async () => {
  if (props.isEdit) {
    await submitBrandUpdate()
    return
  }
  await submitBrandCreate()
}

const handleBrandSubmit = async () => {
  if (submitLoading.value || !(await validateBrandForm())) return
  if (!(await confirmBrandSubmitSafely())) return
  submitLoading.value = true
  try {
    await saveBrand()
  } catch (error: unknown) {
    console.error('Failed to save brand:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    submitLoading.value = false
  }
}
const handleBrandReset = () => {
  brandFromRef.value?.resetFields()
  brand.value = Object.assign({}, defaultBrand)
}
</script>

<template>
  <el-card class="form-container" shadow="never">
    <el-form :model="brand" :rules="rules" ref="brandFromRef" label-width="150px">
      <el-form-item :label="t('product.brandName')" prop="name">
        <el-input v-model="brand.name"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.brandInitial')">
        <el-input v-model="brand.firstLetter"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.brandLogo')" prop="logo">
        <single-upload v-model="brand.logo"></single-upload>
      </el-form-item>
      <el-form-item :label="t('product.brandBanner')">
        <single-upload v-model="brand.bigPic"></single-upload>
      </el-form-item>
      <el-form-item :label="t('product.brandStory')">
        <el-input :placeholder="t('oms.order.list.notePlaceholder')" type="textarea" v-model="brand.brandStory" :autosize="true"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.sort')" prop="sort">
        <el-input v-model.number="brand.sort"></el-input>
      </el-form-item>
      <el-form-item :label="t('product.isDisplay')">
        <el-radio-group v-model="brand.showStatus">
          <el-radio :label="1">{{ t('role.page.yes') }}</el-radio>
          <el-radio :label="0">{{ t('role.page.no') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <el-form-item :label="t('product.brandManufacturer')">
        <el-radio-group v-model="brand.factoryStatus">
          <el-radio :label="1">{{ t('role.page.yes') }}</el-radio>
          <el-radio :label="0">{{ t('role.page.no') }}</el-radio>
        </el-radio-group>
      </el-form-item>
      <el-form-item>
        <el-button type="primary" @click="handleBrandSubmit()">{{ t('common.submit') }}</el-button>
        <el-button v-if="!props.isEdit" @click="handleBrandReset()">{{ t('common.reset') }}</el-button>
      </el-form-item>
    </el-form>
  </el-card>
</template>

<style></style>
