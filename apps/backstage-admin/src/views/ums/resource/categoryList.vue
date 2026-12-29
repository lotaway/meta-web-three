<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { dayjs, ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { Tickets } from '@element-plus/icons-vue'
import { resourceCategoryListAllAPI, resourceCategoryCreateAPI, resourceCategoryUpdateAPI, resourceCategoryDeleteByIdAPI } from '@/apis/resourceCategory'
import type { UmsResourceCategory } from '@/types/resource'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()
const list = ref<UmsResourceCategory[]>([])
const listLoading = ref(false)
const formRef = ref<FormInstance>()
const dialogLoading = ref(false)
const rules = computed<FormRules>(() => ({
  name: [{ required: true, message: t('ums.resourceCategoryManagement.nameRequired'), trigger: 'blur' }],
  sort: [{ type: 'number', min: 0, message: t('ums.resourceCategoryManagement.invalidSort'), trigger: 'change' }]
}))
let disposed = false
let listRequestId = 0
onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
})
const getList = async () => {
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const res = await resourceCategoryListAllAPI()
    if (disposed || requestId !== listRequestId) return
    list.value = res.data
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load resource category list:', error)
    ElMessage.error(t('ums.resourceCategoryManagement.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}
onMounted(() => {
  getList()
})
const defaultResourceCategory: UmsResourceCategory = {
  name: '',
  sort: 0
}
const resourceCategory = ref(Object.assign({}, defaultResourceCategory))
const dialogVisible = ref(false)
const isEdit = ref(false)
const dialogTitle = computed(() => t(isEdit.value ? 'ums.resourceCategoryManagement.editTitle' : 'ums.resourceCategoryManagement.addTitle'))
const handleAdd = () => {
  dialogVisible.value = true
  isEdit.value = false
  resourceCategory.value = Object.assign({}, defaultResourceCategory)
}
const handleUpdate = (_index: number, row: UmsResourceCategory) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('ums.resourceCategoryManagement.invalidId'))
    return
  }
  dialogVisible.value = true
  isEdit.value = true
  resourceCategory.value = Object.assign({}, row)
}
const handleDelete = async (_index: number, row: UmsResourceCategory) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('ums.resourceCategoryManagement.invalidId'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteCategory'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm resource category deletion:', error)
      ElMessage.error(t('ums.resourceCategoryManagement.deleteFailed'))
    }
    return
  }
  try {
    await resourceCategoryDeleteByIdAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    console.error('Failed to delete resource category:', error)
    ElMessage.error(t('ums.resourceCategoryManagement.deleteFailed'))
  }
}
const saveResourceCategory = async () => {
  if (!resourceCategory.value.name.trim() || !Number.isSafeInteger(resourceCategory.value.sort) || resourceCategory.value.sort < 0) {
    ElMessage.warning(t('ums.resourceCategoryManagement.invalidForm'))
    return false
  }
  if (isEdit.value) {
    const id = resourceCategory.value.id
    if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
      ElMessage.warning(t('ums.resourceCategoryManagement.invalidId'))
      return false
    }
    await resourceCategoryUpdateAPI(id, resourceCategory.value)
    ElMessage.success(t('message.modifySuccess'))
  } else {
    await resourceCategoryCreateAPI(resourceCategory.value)
    ElMessage.success(t('message.operationSuccess'))
  }
  return true
}

const handleDialogConfirm = async () => {
  if (dialogLoading.value || !formRef.value) return
  try {
    await formRef.value.validate()
  } catch {
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm resource category save:', error)
      ElMessage.error(t('ums.resourceCategoryManagement.saveFailed'))
    }
    return
  }
  dialogLoading.value = true
  try {
    if (await saveResourceCategory()) {
      dialogVisible.value = false
      await getList()
    }
  } catch (error: unknown) {
    console.error('Failed to save resource category:', error)
    ElMessage.error(t('ums.resourceCategoryManagement.saveFailed'))
  } finally {
    dialogLoading.value = false
  }
}
const formatDateTime = (time: string) => {
  if (!time) {
    return t('ums.resourceCategoryManagement.notAvailable')
  }
  return dayjs(time).format('YYYY-MM-DD HH:mm:ss')
}
</script>

<template>
  <div class="app-container">
    <el-card shadow="never" class="operate-container">
      <el-icon class="el-icon-middle">
        <tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()">{{ t('common.add') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="resourceCategoryTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceCategoryManagement.name')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceCategoryManagement.createTime')" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.createTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceCategoryManagement.sort')" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceCategoryManagement.actions')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as UmsResourceCategory)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as UmsResourceCategory)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <el-dialog class="responsive-dialog"  :title="dialogTitle" v-model="dialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-form :model="resourceCategory" ref="formRef" :rules="rules" label-width="150px" size="small">
        <el-form-item  :label="t('ums.resourceCategoryManagement.name')">
          <el-input v-model="resourceCategory.name" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item  :label="t('ums.resourceCategoryManagement.sort')">
          <el-input v-model.number="resourceCategory.sort" style="width: 250px"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" :loading="dialogLoading" @click="handleDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style>@media (max-width: 768px) {
  :deep(.responsive-dialog .el-form-item) {
    display: flex;
    flex-direction: column;
    align-items: stretch;
  }

  :deep(.responsive-dialog .el-form-item__label) {
    width: 100% !important;
    text-align: left;
  }

  :deep(.responsive-dialog .el-form-item__content) {
    width: 100%;
    margin-left: 0 !important;
  }

  :deep(.responsive-dialog .el-input),
  :deep(.responsive-dialog .el-select),
  :deep(.responsive-dialog .el-input-number) {
    max-width: 100%;
  }
}
</style>
