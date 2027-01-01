<script setup lang="ts">
import { ref, onMounted } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { fetchAllResourceList } from '@/apis/resource'
import { resourceCategoryListAllAPI } from '@/apis/resourceCategory'
import { roleAllocResourceAPI, roleListResourceById } from '@/apis/role'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { UmsResource, UmsResourceCategory } from '@/types/resource'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()
const roleId = ref<number | null>(null)
const loading = ref(false)
const saving = ref(false)
const allResource = ref<UmsResource[]>([])
const allResourceCate = ref<UmsResourceCategory[]>([])
const isValidId = (id: unknown): id is number =>
  typeof id === 'number' && Number.isSafeInteger(id) && id > 0

const parseRoleId = (value: unknown) => {
  const id = Number(Array.isArray(value) ? value[0] : value)
  return isValidId(id) ? id : null
}

const getAllResourceCateList = async () => {
  const res = await resourceCategoryListAllAPI()
  allResourceCate.value = (res.data ?? []).map(item => ({ ...item, checked: false }))
}
const getAllResourceList = async () => {
  const res = await fetchAllResourceList()
  allResource.value = (res.data ?? []).map(item => ({ ...item, checked: false }))
}
const getResourceByRole = async () => {
  if (!isValidId(roleId.value)) return
  const res = await roleListResourceById(roleId.value)
  const allocResource = res.data ?? []
  allResource.value.forEach(item => {
    item.checked = isValidId(item.id) && getResourceChecked(item.id, allocResource)
  })
  allResourceCate.value.forEach(item => {
    item.checked = isValidId(item.id) && isAllChecked(item.id)
  })
}
onMounted(async () => {
  const id = parseRoleId(route.query.roleId)
  if (!id) {
    ElMessage.error(t('message.operationFailed'))
    router.back()
    return
  }
  roleId.value = id
  loading.value = true
  try {
    await getAllResourceCateList()
    await getAllResourceList()
    await getResourceByRole()
  } catch (error: unknown) {
    console.error('Failed to load role resource allocation:', error)
    ElMessage.error(t('message.operationFailed'))
  } finally {
    loading.value = false
  }
})
const getResourceByCate = (categoryId: number | undefined) =>
  isValidId(categoryId) ? allResource.value.filter(item => item.categoryId === categoryId) : []
const getResourceChecked = (resourceId: number, allocResource: UmsResource[]) =>
  allocResource.some(item => item.id === resourceId)
const isIndeterminate = (categoryId: number | undefined) => {
  const resources = getResourceByCate(categoryId)
  const selectedCount = resources.filter(item => item.checked).length
  return selectedCount > 0 && selectedCount < resources.length
}
const isAllChecked = (categoryId: number | undefined) => {
  const resources = getResourceByCate(categoryId)
  return resources.length > 0 && resources.every(item => item.checked)
}
const collectResourceIds = () =>
  allResource.value.flatMap(item => item.checked && isValidId(item.id) ? [item.id] : []).join(',')

const confirmAllocResource = async () => {
  await ElMessageBox.confirm(t('dialog.confirmAssignResource'), t('dialog.title'), {
    confirmButtonText: t('common.confirm'),
    cancelButtonText: t('common.cancel'),
    type: 'warning'
  })
}

const handleSave = async () => {
  const currentRoleId = roleId.value
  if (saving.value || !isValidId(currentRoleId)) return
  saving.value = true
  try {
    await confirmAllocResource()
    await roleAllocResourceAPI({ roleId: currentRoleId, resourceIds: collectResourceIds() })
    ElMessage.success(t('message.operationSuccess'))
    router.back()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to assign role resources:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    saving.value = false
  }
}
const handleClear = () => {
  allResourceCate.value.forEach(item => {
    item.checked = false
  })
  allResource.value.forEach(item => {
    item.checked = false
  })
}
const handleCheckAllChange = (cate: UmsResourceCategory) => {
  if (!isValidId(cate.id)) return
  getResourceByCate(cate.id).forEach(item => { item.checked = Boolean(cate.checked) })
}
const handleCheckChange = (resource: UmsResource) => {
  if (!isValidId(resource.categoryId)) return
  allResourceCate.value.forEach(item => {
    if (item.id === resource.categoryId) item.checked = isAllChecked(resource.categoryId)
  })
}
</script>

<template>
  <el-card class="form-container" shadow="never" v-loading="loading">
    <div v-for="(cate, index) in allResourceCate" :class="index === 0 ? 'top-line' : null" :key="'cate' + cate.id">
      <el-row class="table-layout" style="background: #F2F6FC;">
        <el-checkbox v-model="cate.checked" :indeterminate="isIndeterminate(cate.id)"
          @change="handleCheckAllChange(cate)">
          {{ cate.name }}
        </el-checkbox>
      </el-row>
      <el-row class="table-layout">
        <el-col :xs="24" :sm="12" :md="8" v-for="resource in getResourceByCate(cate.id)" :key="resource.id" style="padding: 4px 0">
          <el-checkbox v-model="resource.checked" @change="handleCheckChange(resource)">
            {{ resource.name }}
          </el-checkbox>
        </el-col>
      </el-row>
    </div>
    <div style="margin-top: 20px" align="center">
      <el-button type="primary" :loading="saving" :disabled="loading" @click="handleSave">{{ t('common.save') }}</el-button>
      <el-button :disabled="loading || saving" @click="handleClear">{{ t('ums.clear') }}</el-button>
    </div>
  </el-card>
</template>

<style scoped>
.table-layout {
  padding: 20px;
  border-left: 1px solid #DCDFE6;
  border-right: 1px solid #DCDFE6;
  border-bottom: 1px solid #DCDFE6;
}

.top-line {
  border-top: 1px solid #DCDFE6;
}
</style>
