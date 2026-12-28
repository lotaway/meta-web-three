<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { Search, Tickets } from '@element-plus/icons-vue'
import { getHomeNewProductListAPI, homeNewProductUpdateRecommendStatusAPI, homeNewProductDeleteByIdsAPI, homeNewProductCreateAPI, homeNewProductUpdateSortByIdAPI } from '@/apis/newProduct';
import { getProductListAPI } from '@/apis/product';
import type { NewProductQueryParam, SmsHomeNewProduct } from '@/types/newProduct';
import type { PmsProduct } from '@/types/product';
import { useI18n } from 'vue-i18n'

const { t } = useI18n()

const listQuery = ref<NewProductQueryParam>({
  pageNum: 1,
  pageSize: 10
})
const recommendOptions = ref([
  {
    label: t('promotion.notRecommended'),
    value: 0
  },
  {
    label: t('promotion.recommended'),
    value: 1
  }
])
const list = ref<SmsHomeNewProduct[]>([])
const total = ref(0)
const listLoading = ref(false)
let disposed = false
let listRequestId = 0
let dialogRequestId = 0
const getList = async () => {
  if (disposed) return
  const requestId = ++listRequestId
  const params = { ...listQuery.value }
  listLoading.value = true
  try {
    const res = await getHomeNewProductListAPI(params)
    if (!disposed && requestId === listRequestId) {
      list.value = res.data.list
      total.value = res.data.total
      multipleSelection.value = []
    }
  } catch (error: unknown) {
    if (!disposed && requestId === listRequestId) {
      console.error('Failed to load home new products:', error)
      ElMessage.error(t('common.queryFailed'))
    }
  } finally {
    if (!disposed && requestId === listRequestId) listLoading.value = false
  }
}

onMounted(() => {
  getList()
})

onBeforeUnmount(() => {
  disposed = true
  listRequestId += 1
  dialogRequestId += 1
})

const dialogData = ref({
  list: [] as PmsProduct[],
  total: 0,
  multipleSelection: [] as PmsProduct[],
  listQuery: {
    keyword: '',
    pageNum: 1,
    pageSize: 5
  }
})
const selectDialogVisible = ref(false)

const multipleSelection = ref<SmsHomeNewProduct[]>([])
const operates = ref([
  {
    label: t('promotion.setRecommended'),
    value: 0
  },
  {
    label: t('promotion.cancelRecommendation'),
    value: 1
  },
  {
    label: t('common.delete'),
    value: 2
  }
])
const operateType = ref()

const sortDialogVisible = ref(false)
const sortDialogData = ref({ sort: 0, id: 0 })

const handleResetSearch = () => {
  listQuery.value = { pageNum: 1, pageSize: 10 }
  getList()
};

const handleSearchList = () => {
  listQuery.value.pageNum = 1
  getList()
}

const handleSelectionChange = (val: SmsHomeNewProduct[]) => {
  multipleSelection.value = val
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

const handleRecommendStatusStatusChange = (index: number, row: SmsHomeNewProduct) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0 && row.recommendStatus !== undefined) {
    void updateRecommendStatusStatus([row.id], row.recommendStatus)
  }
}

const handleDelete = async (index: number, row: SmsHomeNewProduct) => {
  if (row.id && Number.isSafeInteger(row.id) && row.id > 0) await deleteNewProduct([row.id])
}

const batchOperateHandlers: Record<number, (ids: number[]) => Promise<void>> = {
  0: ids => updateRecommendStatusStatus(ids, 1),
  1: ids => updateRecommendStatusStatus(ids, 0),
  2: ids => deleteNewProduct(ids)
}

const handleBatchOperate = async () => {
  if (multipleSelection.value.length < 1) {
    ElMessage.warning({
      message: t('promotion.selectRecord'),
      duration: 1000
    })
    return
  }
  const handler = batchOperateHandlers[operateType.value as number]
  if (!handler) {
    ElMessage.warning({
      message: t('promotion.selectBatchOperation'),
      duration: 1000
    })
    return
  }
  const ids = multipleSelection.value.flatMap(item => typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0 ? [item.id] : [])
  if (!ids.length) {
    ElMessage.warning(t('promotion.selectRecord'))
    return
  }
  await handler(ids)
}

const handleSelectProduct = () => {
  selectDialogVisible.value = true;
  getDialogList()
}

const handleSelectSearch = () => {
  getDialogList();
};

const handleDialogSizeChange = (val: number) => {
  dialogData.value.listQuery.pageNum = 1
  dialogData.value.listQuery.pageSize = val
  getDialogList()
};

const handleDialogCurrentChange = (val: number) => {
  dialogData.value.listQuery.pageNum = val
  getDialogList()
};

const handleDialogSelectionChange = (val: PmsProduct[]) => {
  dialogData.value.multipleSelection = val
}

const buildSelectedProducts = () => dialogData.value.multipleSelection.flatMap(item =>
  typeof item.id === 'number' && Number.isSafeInteger(item.id) && item.id > 0
    ? [{ productId: item.id, productName: item.name }]
    : []
)

const confirmAddNewProduct = () => ElMessageBox.confirm(t('dialog.confirmAdd'), t('dialog.title'), {
  confirmButtonText: t('common.confirm'),
  cancelButtonText: t('common.cancel'),
  type: 'warning'
})

const handleSelectDialogConfirm = async () => {
  const products = buildSelectedProducts()
  if (!products.length) {
    ElMessage.warning({
      message: t('promotion.selectRecord'),
      duration: 1000
    })
    return
  }
  try {
    await confirmAddNewProduct()
    await homeNewProductCreateAPI(products)
    selectDialogVisible.value = false
    dialogData.value.multipleSelection = []
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.addSuccess') })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to add home new products:', error)
      ElMessage.error(t('common.submitFailed'))
    }
  }
}

const handleEditSort = (index: number, row: SmsHomeNewProduct) => {
  if (!row.id || !Number.isSafeInteger(row.id) || row.id <= 0) return
  sortDialogVisible.value = true
  sortDialogData.value.sort = row.sort ?? 0
  sortDialogData.value.id = row.id
};

const handleUpdateSort = async () => {
  if (!Number.isSafeInteger(sortDialogData.value.id) || sortDialogData.value.id <= 0) {
    ElMessage.error(t('common.operationFailed'))
    return
  }
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeSort'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeNewProductUpdateSortByIdAPI(sortDialogData.value)
    sortDialogVisible.value = false
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.updateSuccess') })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update home new product sort:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
}

const updateRecommendStatusStatus = async (ids: number[], status: number) => {
  if (!ids.length) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmChangeRecommend'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeNewProductUpdateRecommendStatusAPI({ ids: ids.join(','), recommendStatus: status })
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.updateSuccess') })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to update home new product recommendation:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
};

const deleteNewProduct = async (ids: number[]) => {
  if (!ids.length) return
  try {
    await ElMessageBox.confirm(t('dialog.confirmDeleteRecommend'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    await homeNewProductDeleteByIdsAPI({ ids: ids.join(',') })
    await getList()
    ElMessage.success({ type: 'success', message: t('promotion.deleteSuccess') })
  } catch (error: unknown) {
    if (error !== 'cancel' && error !== 'close') {
      console.error('Failed to delete home new products:', error)
      ElMessage.error(t('common.operationFailed'))
    }
  }
}

const getDialogList = async () => {
  if (disposed) return
  const requestId = ++dialogRequestId
  const params = { ...dialogData.value.listQuery }
  try {
    const res = await getProductListAPI(params)
    if (!disposed && requestId === dialogRequestId) {
      dialogData.value.list = res.data.list
      dialogData.value.total = res.data.total
    }
  } catch (error: unknown) {
    if (!disposed && requestId === dialogRequestId) {
      console.error('Failed to load product selection list:', error)
      ElMessage.error(t('common.queryFailed'))
    }
  }
};

const formatRecommendStatus = (status: number) => {
  if (status === 1) {
    return t('promotion.recommended')
  } else {
    return t('promotion.notRecommended')
  }
};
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
          <el-form-item :label="t('product.productName')">
            <el-input v-model="listQuery.productName" class="input-width" :placeholder="t('product.productName')"></el-input>
          </el-form-item>
          <el-form-item :label="t('promotion.recommendStatus')">
            <el-select v-model="listQuery.recommendStatus" :placeholder="t('product.all')" clearable class="input-width"
              style="width: 140px;">
              <el-option v-for="item in recommendOptions" :key="item.value" :label="item.label" :value="item.value">
              </el-option>
            </el-select>
          </el-form-item>
        </el-form>
      </div>
    </el-card>
    <el-card class="operate-container" shadow="never">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
      <el-button class="btn-add" @click="handleSelectProduct()">{{ t('promotion.selectProduct') }}</el-button>
    </el-card>
    <div class="table-container">
      <el-table ref="newProductTable" :data="list" style="width: 100%;" @selection-change="handleSelectionChange"
        v-loading="listLoading" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('common.id')" width="120" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productName')" align="center">
          <template #default="scope">{{ scope.row.productName }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.recommendStatus')" width="200" align="center">
          <template #default="scope">
            <el-switch @change="handleRecommendStatusStatusChange(scope.$index, scope.row as SmsHomeNewProduct)" :active-value="1"
              :inactive-value="0" v-model="scope.row.recommendStatus">
            </el-switch>
          </template>
        </el-table-column>
        <el-table-column :label="t('promotion.sort')" width="160" align="center">
          <template #default="scope">{{ scope.row.sort }}</template>
        </el-table-column>
        <el-table-column :label="t('promotion.status')" width="160" align="center">
          <template #default="scope">{{ formatRecommendStatus(scope.row.recommendStatus) }}</template>
        </el-table-column>
        <el-table-column :label="t('common.operations')" width="180" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleEditSort(scope.$index, scope.row as SmsHomeNewProduct)">{{ t('promotion.setSort') }}
            </el-button>
            <el-button size="small" type="primary" link @click="handleDelete(scope.$index, scope.row as SmsHomeNewProduct)">{{ t('common.delete') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
    <div class="batch-operate-container">
      <el-select v-model="operateType" :placeholder="t('promotion.batchOperation')">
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
    <el-dialog v-model="selectDialogVisible" :title="t('promotion.selectProduct')" width="50%">
      <el-input v-model="dialogData.listQuery.keyword" style="width: 250px;margin-bottom: 20px" :placeholder="t('promotion.productNameSearch')">
        <template #append>
          <el-button :icon="Search" @click="handleSelectSearch()"></el-button>
        </template>
      </el-input>
      <el-table :data="dialogData.list" @selection-change="handleDialogSelectionChange" border>
        <el-table-column type="selection" width="60" align="center"></el-table-column>
        <el-table-column :label="t('product.productName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column :label="t('product.productSn')" width="160" align="center">
          <template #default="scope">NO.{{ scope.row.productSn }}</template>
        </el-table-column>
        <el-table-column :label="t('product.price')" width="120" align="center">
          <template #default="scope">￥{{ scope.row.price }}</template>
        </el-table-column>
      </el-table>
      <div class="pagination-container">
        <el-pagination background @size-change="handleDialogSizeChange" @current-change="handleDialogCurrentChange"
          layout="prev, pager, next" v-model:current-page="dialogData.listQuery.pageNum"
          :page-size="dialogData.listQuery.pageSize" :page-sizes="[5, 10, 15]" :total="dialogData.total">
        </el-pagination>
      </div>
      <div style="clear: both;"></div>
      <template #footer>
        <div>
          <el-button @click="selectDialogVisible = false">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleSelectDialogConfirm()">{{ t('common.confirm') }}</el-button>
        </div>
      </template>
    </el-dialog>
    <el-dialog v-model="sortDialogVisible" :title="t('promotion.setSort')" width="40%">
      <el-form :model="sortDialogData" label-width="150px">
        <el-form-item :label="t('promotion.sort')">
          <el-input v-model="sortDialogData.sort" style="width: 200px"></el-input>
        </el-form-item>
      </el-form>
      <template #footer>
        <span>
          <el-button @click="sortDialogVisible = false" size="small">{{ t('common.cancel') }}</el-button>
          <el-button type="primary" @click="handleUpdateSort" size="small">{{ t('common.confirm') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<style></style>
