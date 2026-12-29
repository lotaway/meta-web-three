<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { Search, Tickets } from '@element-plus/icons-vue'
import { dayjs, ElMessage, ElMessageBox, type FormInstance, type FormRules } from 'element-plus'
import { getResourceListAPI, resourceCreateAPI, resourceUpdateAPI, resourceDeleteByIdAPI } from '@/apis/resource'
import { resourceCategoryListAllAPI } from '@/apis/resourceCategory'
import type { ResourceQueryParam, UmsResource } from '@/types/resource'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()

const listQuery = ref<ResourceQueryParam>({
  pageNum: 1,
  pageSize: 10,
})
const list = ref<UmsResource[]>([])
const total = ref<number>(0)
const listLoading = ref(false)
const categoryLoading = ref(false)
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
    const res = await getResourceListAPI(listQuery.value)
    if (disposed || requestId !== listRequestId) return
    list.value = res.data.list
    total.value = res.data.total
  } catch (error: unknown) {
    if (disposed || requestId !== listRequestId) return
    console.error('Failed to load resource list:', error)
    ElMessage.error(t('ums.resourceManagement.loadFailed'))
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

const categoryOptions = ref<{ label: string; value: number }[]>([])
const defaultCategoryId = ref<number>()
const getCateList = async () => {
  categoryLoading.value = true
  try {
    const res = await resourceCategoryListAllAPI()
    if (disposed) return
    categoryOptions.value = res.data.flatMap(item => {
      const id = item.id
      return typeof id === 'number' && Number.isSafeInteger(id) && id > 0
        ? [{ label: item.name, value: id }]
        : []
    })
    defaultCategoryId.value = categoryOptions.value[0]?.value
  } catch (error: unknown) {
    if (disposed) return
    console.error('Failed to load resource categories:', error)
    ElMessage.error(t('ums.resourceManagement.loadCategoriesFailed'))
  } finally {
    if (!disposed) categoryLoading.value = false
  }
}

onMounted(() => {
  void getList()
  void getCateList()
})

const defaultResource: UmsResource = {
  name: '',
  url: '',
  description: '',
  categoryId: 0
}
const resource = ref(Object.assign({}, defaultResource))
const dialogVisible = ref(false)
const isEdit = ref(false)
const dialogLoading = ref(false)
const formRef = ref<FormInstance>()
const dialogTitle = computed(() => t(isEdit.value ? 'ums.resourceManagement.editTitle' : 'ums.resourceManagement.addTitle'))
const rules = computed<FormRules>(() => ({
  name: [{ required: true, message: t('ums.resourceManagement.nameRequired'), trigger: 'blur' }],
  url: [{ required: true, message: t('ums.resourceManagement.urlRequired'), trigger: 'blur' }],
  categoryId: [{ type: 'number', required: true, min: 1, message: t('ums.resourceManagement.categoryRequired'), trigger: 'change' }]
}))

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  void getList()
}

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleSizeChange = (val: number) => {
  listQuery.value.pageNum = 1
  listQuery.value.pageSize = val
  getList()
}

const handleCurrentChange = (val: number) => {
  listQuery.value.pageNum = val
  getList()
}

const handleAdd = () => {
  dialogVisible.value = true
  isEdit.value = false
  resource.value = Object.assign({}, defaultResource)
  if (defaultCategoryId.value) {
    resource.value.categoryId = defaultCategoryId.value
  }
}

const handleDelete = async (_index: number, row: UmsResource) => {
  const id = row.id
  if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
    ElMessage.warning(t('ums.resourceManagement.invalidId'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteResource'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning',
    })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm resource deletion:', error)
      ElMessage.error(t('ums.resourceManagement.deleteFailed'))
    }
    return
  }
  try {
    await resourceDeleteByIdAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    console.error('Failed to delete resource:', error)
    ElMessage.error(t('ums.resourceManagement.deleteFailed'))
  }
}

const handleUpdate = (_index: number, row: UmsResource) => {
  if (typeof row.id !== 'number' || !Number.isSafeInteger(row.id) || row.id <= 0) {
    ElMessage.warning(t('ums.resourceManagement.invalidId'))
    return
  }
  dialogVisible.value = true
  isEdit.value = true
  resource.value = Object.assign({}, row)
}

const confirmResourceSave = () => ElMessageBox.confirm(t('dialog.confirmAction'), t('dialog.title'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning',
})

const saveResource = async () => {
  if (!resource.value.name.trim() || !resource.value.url.trim() || !Number.isSafeInteger(resource.value.categoryId) || resource.value.categoryId <= 0) {
    ElMessage.warning(t('ums.resourceManagement.invalidForm'))
    return
  }
  if (isEdit.value) {
    const id = resource.value.id
    if (typeof id !== 'number' || !Number.isSafeInteger(id) || id <= 0) {
      ElMessage.warning(t('ums.resourceManagement.invalidId'))
      return
    }
    await resourceUpdateAPI(id, resource.value)
    ElMessage.success(t('message.modifySuccess'))
  } else {
    await resourceCreateAPI(resource.value)
    ElMessage.success(t('message.operationSuccess'))
  }
  dialogVisible.value = false
  await getList()
}

const handleDialogConfirm = async () => {
  if (dialogLoading.value || !formRef.value) return
  try {
    await formRef.value.validate()
  } catch {
    return
  }
  try {
    await confirmResourceSave()
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to confirm resource save:', error)
      ElMessage.error(t('ums.resourceManagement.saveFailed'))
    }
    return
  }
  dialogLoading.value = true
  try {
    await saveResource()
  } catch (error: unknown) {
    console.error('Failed to save resource:', error)
    ElMessage.error(t('ums.resourceManagement.saveFailed'))
  } finally {
    dialogLoading.value = false
  }
}

const handleShowCategory = () => {
  router.push({ path: '/ums/resourceCategory' })
}

const formatDateTime = (time: string) => {
  if (!time) {
    return t('ums.resourceManagement.notAvailable')
  }
  return dayjs(time).format('YYYY-MM-DD HH:mm:ss')
}
</script>

<template>
  <div class="app-container">
    <el-card class="filter-container" shadow="never">
      <div>
        <el-icon class="el-icon-middle">
          <Search />
        </el-icon>
        <span>{{ t('role.page.filterSearch') }}</span>
        <el-button style="float:right" type="primary" @click="handleSearchList()">
          {{ t('role.page.querySearch') }}
        </el-button>
        <el-button style="float:right;margin-right: 15px" @click="handleResetSearch()">
          {{ t('common.reset') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('mes.scheduling.resourceName')">
            <el-input v-model="listQuery.nameKeyword" class="input-width" :placeholder="t('mes.scheduling.resourceName')" clearable></el-input>
          </el-form-item>
          <el-form-item :label="t('ums.resourcePath')">
            <el-input v-model="listQuery.urlKeyword" class="input-width" :placeholder="t('ums.resourcePathPlain')" clearable></el-input>
          </el-form-item>
          <el-form-item :label="t('ums.resourceCategory')">
            <el-select v-model="listQuery.categoryId" :placeholder="t('product.all')" clearable class="input-width"
              style="width: 150px;">
              <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <i class="el-icon-tickets"></i>
      <el-icon class="el-icon-middle">
        <tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAdd()" style="margin-left: 20px">{{ t('common.add') }}</el-button>
      <el-button class="btn-add" @click="handleShowCategory()">{{ t('ums.resourceCategoryPlain') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="resourceTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourcePath')" align="center">
          <template #default="scope">{{ scope.row.url }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceManagement.description')" align="center">
          <template #default="scope">{{ scope.row.description }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceManagement.createTime')" width="160" align="center">
          <template #default="scope">{{ formatDateTime(scope.row.createTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('ums.resourceManagement.actions')" width="140" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleUpdate(scope.$index, scope.row as UmsResource)">
              {{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as UmsResource)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" v-model:current-page="listQuery.pageNum"
        :page-size="listQuery.pageSize" :page-sizes="[10, 15, 20]" :total="total">
      </el-pagination>
    </div>
    <el-dialog class="responsive-dialog" :title="dialogTitle" v-model="dialogVisible" width="min(640px, calc(100vw - 32px))">
      <el-form :model="resource" ref="formRef" :rules="rules" label-width="150px">
        <el-form-item  :label="t('ums.resourceName')">
          <el-input v-model="resource.name" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item  :label="t('ums.resourcePath')">
          <el-input v-model="resource.url" style="width: 250px"></el-input>
        </el-form-item>
        <el-form-item  :label="t('ums.resourceCategory')">
          <el-select v-loading="categoryLoading" v-model="resource.categoryId"  :placeholder="t('product.all')" clearable style="width: 250px">
            <el-option v-for="item in categoryOptions" :key="item.value" :label="item.label" :value="item.value">
            </el-option>
          </el-select>
        </el-form-item>
        <el-form-item  :label="t('ums.resourceManagement.description')">
          <el-input v-model="resource.description" type="textarea" :rows="5" style="width: 250px"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span class="dialog-footer">
          <el-button @click="dialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleDialogConfirm()">{{ t('common.confirm') }}</el-button>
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
