<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { useRouter } from 'vue-router'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getBrandListAPI, brandUpdateShowStatusAPI, brandUpdateFactoryStatusAPI, brandDeleteByIdAPI } from '@/apis/brand'
import { Search, Tickets } from '@element-plus/icons-vue'
import type { PmsBrand } from '@/types/brand'
import type { PageParam } from '@/types/common'
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const router = useRouter()

const listQuery = ref<PageParam>({
  keyword: '',
  pageNum: 1,
  pageSize: 10
})
const list = ref<PmsBrand[]>([])
const multipleSelection = ref<PmsBrand[]>([])
const listLoading = ref(true)
const total = ref(0)
let disposed = false
let listRequestId = 0
const applyBrandListResponse = (data: Awaited<ReturnType<typeof getBrandListAPI>>['data']) => {
  list.value = data.list
  total.value = data.total
  multipleSelection.value = []
}

const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  listLoading.value = true
  try {
    const response = await getBrandListAPI({ ...listQuery.value })
    if (!disposed && requestId === listRequestId) applyBrandListResponse(response.data)
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load brands:', error)
      ElMessage.error(t('message.operationFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

const handleSearchBrand = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleAddBrand = () => {
  router.push({ path: '/pms/addBrand' })
}

const handleUpdateBrand = (index: number, row: PmsBrand) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0) {
    router.push({ path: '/pms/updateBrand', query: { id: row.id } })
  }
}

const handleDeleteBrand = async (row: PmsBrand) => {
  const id = row.id
  if (!id || !Number.isSafeInteger(id) || id <= 0) return ElMessage.error(t('message.operationFailed'))
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteBrand'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'), cancelButtonText: t('common.cancel'), type: 'warning'
    })
    await brandDeleteByIdAPI(id)
    ElMessage.success(t('common.deleteSuccess'))
    await getList()
  } catch (error: unknown) {
    if (error === 'cancel' || error === 'close') return
    console.error('Failed to delete brand:', error)
    ElMessage.error(t('common.deleteFailed'))
  }
}

const handleSelectionChange = (val: PmsBrand[]) => {
  multipleSelection.value = val
}

const getProductList = (row: PmsBrand) => {
  router.push({ path: '/pms/product', query: { brandId: row.id } })
}

const handleFactoryStatusChange = async (index: number, row: PmsBrand) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  try {
    await brandUpdateFactoryStatusAPI({ ids: row.id.toString(), factoryStatus: row.factoryStatus })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update brand factory status:', error)
    row.factoryStatus = row.factoryStatus === 0 ? 1 : 0
    ElMessage.error(t('message.modifyFailed'))
  }
}

const handleShowStatusChange = async (index: number, row: PmsBrand) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  try {
    await brandUpdateShowStatusAPI({ ids: row.id.toString(), showStatus: row.showStatus })
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update brand show status:', error)
    row.showStatus = row.showStatus === 0 ? 1 : 0
    ElMessage.error(t('message.modifyFailed'))
  }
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

const operates = ref([
  {
    label: t('product.showBrand'),
    value: "showBrand"
  },
  {
    label: t('product.hideBrand'),
    value: "hideBrand"
  }
])

const operateType = ref<string | null>()

const resolveShowStatus = () => {
  if (operateType.value === 'showBrand') return 1
  if (operateType.value === 'hideBrand') return 0
  return null
}

const getBatchBrandOperation = () => {
  if (!multipleSelection.value.length) {
    ElMessage.warning(t('message.selectOneRecord'))
    return null
  }
  const showStatus = resolveShowStatus()
  if (showStatus === null) {
    ElMessage.warning(t('message.selectOperationType'))
    return null
  }
  const selectedIds = multipleSelection.value.flatMap(item =>
    typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0 ? [item.id] : []
  )
  if (!selectedIds.length) {
    ElMessage.warning(t('message.selectOneRecord'))
    return null
  }
  return { ids: selectedIds.join(','), showStatus }
}

const handleBatchOperate = async () => {
  const operation = getBatchBrandOperation()
  if (!operation) return
  try {
    await brandUpdateShowStatusAPI(operation)
    await getList()
    ElMessage.success(t('message.modifySuccess'))
  } catch (error: unknown) {
    console.error('Failed to update brand visibility in batch:', error)
    ElMessage.error(t('message.operationFailed'))
  }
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
        <el-button style="float: right" @click="handleSearchBrand()" type="primary">
          {{ t('product.queryResult') }}
        </el-button>
      </div>
      <div style="margin-top: 15px">
        <el-form :inline="true" :model="listQuery" label-width="140px">
          <el-form-item :label="t('role.page.inputSearch')">
            <el-input style="width: 203px" v-model="listQuery.keyword" :placeholder="t('product.brandNameKeyword')"></el-input>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleAddBrand()">
        {{ t('common.add') }}
      </el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="brandTable" :data="list" style="width: 100%" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('product.brandName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column :label="t('product.brandInitial')" width="100" align="center">
          <template #default="scope">{{ scope.row.firstLetter }}</template>
        </el-table-column>
        <el-table-column :label="t('product.sort')" width="100" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('product.brandManufacturer')" width="100" align="center">
          <template #default="scope">
            <el-switch @change="handleFactoryStatusChange(scope.$index, scope.row as PmsBrand)" :active-value="1"
              :inactive-value="0" v-model="scope.row.factoryStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.isDisplay')" width="100" align="center">
          <template #default="scope">
            <el-switch @change="handleShowStatusChange(scope.$index, scope.row as PmsBrand)" :active-value="1" :inactive-value="0"
              v-model="scope.row.showStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.related')" width="220" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="getProductList(scope.row as PmsBrand)">{{ t('product.view') }}</el-button>
          </template>
        </el-table-column>
        <el-table-column :label="t('product.operation')" width="200" align="center">
          <template #default="scope">
            <el-button size="small" @click="handleUpdateBrand(scope.$index, scope.row as PmsBrand)">{{ t('common.edit') }}
            </el-button>
            <el-button size="small" type="danger" @click="handleDeleteBrand(scope.$index, scope.row as PmsBrand)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType"  :placeholder="t('product.batchOperate')">
        <el-option v-for="item in operates" :key="item.value" :label="item.label" :value="item.value">
        </el-option>
      </el-select>
      <el-button style="margin-left: 20px" class="search-button" @click="handleBatchOperate()" type="primary">
        {{ t('common.confirm') }}
      </el-button>
    </div>
    <div class="pagination-container">
      <el-pagination background @size-change="handleSizeChange" @current-change="handleCurrentChange"
        layout="total, sizes,prev, pager, next,jumper" :page-size="listQuery.pageSize" :page-sizes="[5, 10, 15]"
        v-model:current-page="listQuery.pageNum" :total="total">
      </el-pagination>
    </div>
  </div>
</template>

<style rel="stylesheet/scss" lang="scss" scoped></style>
