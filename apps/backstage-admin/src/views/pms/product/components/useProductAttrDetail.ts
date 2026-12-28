import { reactive, computed, onBeforeUnmount, onMounted, type Ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import type { FormInstance } from 'element-plus'
import { getProductAttributeCategoryListAPI as fetchProductAttrCateList } from '@/apis/productAttrCate'
import { getProductAttributeListAPI } from '@/apis/productAttr'
import type { PmsProductParam } from '@/types/product'
import type { ElSelectDataVo } from '@/types/common'
import type { PmsProductAttribute, ProductAttrPicVo, ProductAttrVo, ProductParamVo } from '@/types/productAttr'
import type { PmsSkuStock } from '@/types/skuStock'
import { useI18n } from 'vue-i18n'

type SkuSpPair = { key: string; value: string | undefined }

function parseSkuSpData(value: string | undefined): SkuSpPair[] {
  if (!value) return []
  try {
    const parsed: unknown = JSON.parse(value)
    if (!Array.isArray(parsed)) return []
    return parsed.filter((item): item is SkuSpPair =>
      typeof item === 'object'
      && item !== null
      && !Array.isArray(item)
      && 'key' in item
      && typeof item.key === 'string'
      && 'value' in item
      && (typeof item.value === 'string' || item.value === undefined)
    )
  } catch (error: unknown) {
    console.error('Failed to parse SKU specification data:', error)
    return []
  }
}

export const useProductAttrDetail = (isEdit: boolean, emit: (event: 'prev-step' | 'next-step') => void, compProductParam: Ref<PmsProductParam>, productAttrForm: Ref<FormInstance | undefined>) => {
  const { t } = useI18n()
  let productAttrRequestId = 0
  const handleConfirmationError = (error: unknown, action: string) => {
    if (error === 'cancel' || error === 'close') return
    console.error(`Failed to ${action}:`, error)
    ElMessage.error(t('message.operationFailed'))
  }
const state = reactive({
  
  hasEditCreated: false,
  
  productAttributeCategoryOptions: [] as ElSelectDataVo[],
  
  selectProductAttr: [] as ProductAttrVo[],
  
  selectProductParam: [] as ProductParamVo[],
  
  selectProductAttrPics: [] as ProductAttrPicVo[],
  
  addProductAttrValue: '',
  
  activeHtmlName: 'pc'
})


const productId = computed(() => {
  return compProductParam.value.id
})


watch(productId, () => {
  if (isEdit) handleEditCreated()
})


const getProductAttrCateList = async () => {
  try {
    const res = await fetchProductAttrCateList({ pageNum: 1, pageSize: 100 })
    state.productAttributeCategoryOptions = (res.data.list ?? []).map(item => ({
      label: item.name,
      value: item.id!
    }))
  } catch (error: unknown) {
    console.error('Failed to load product attribute categories:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

onMounted(() => {
  void getProductAttrCateList()
})

onBeforeUnmount(() => {
  productAttrRequestId += 1
})


const hasAttrPic = computed(() => {
  if (state.selectProductAttrPics.length < 1) {
    return false
  }
  return true
})



const selectProductPics = computed({
  get: function () {
    const pics: string[] = []
    if (!compProductParam.value.pic || compProductParam.value.pic === '') {
      return pics
    }
    pics.push(compProductParam.value.pic)
    if (!compProductParam.value.albumPics || compProductParam.value.albumPics === '') {
      return pics
    }
    const albumPics = compProductParam.value.albumPics.split(',')
    pics.push(...albumPics)
    return pics
  },
  set: function (newValue) {
    if (!newValue || newValue.length === 0) {
      compProductParam.value.pic = undefined
      compProductParam.value.albumPics = undefined
    } else {
      compProductParam.value.pic = newValue[0]
      compProductParam.value.albumPics = ''
      if (newValue.length > 1) {
        for (let i = 1; i < newValue.length; i++) {
          compProductParam.value.albumPics += newValue[i]
          if (i !== newValue.length - 1) {
            compProductParam.value.albumPics += ','
          }
        }
      }
    }
  }
})



const handleEditCreated = () => {
  if (compProductParam.value.productAttributeCategoryId) {
    handleProductAttrChange(compProductParam.value.productAttributeCategoryId)
  }
  state.hasEditCreated = true
}


const buildSelectProductAttr = (list: PmsProductAttribute[]): ProductAttrVo[] =>
  list.map((item, i) => {
    let options: string[] | undefined = []
    let values: string[] = []
    if (isEdit) {
      if (item.handAddStatus === 1) {
        options = getEditAttrOptions(item.id!)
      }
      values = getEditAttrValues(i)
    }
    return {
      id: item.id,
      name: item.name,
      handAddStatus: item.handAddStatus,
      inputList: item.inputList,
      values,
      options
    }
  })

const buildSelectProductParam = (list: PmsProductAttribute[]): ProductParamVo[] =>
  list.map(item => ({
    id: item.id,
    name: item.name,
    value: isEdit ? getEditParamValue(item.id!) : undefined,
    inputType: item.inputType,
    inputList: item.inputList
  }))






const fetchProductAttrList = async (type: number, categoryId: number) => {
  const res = await getProductAttributeListAPI(categoryId, { pageNum: 1, pageSize: 100, type })
  return res.data.list ?? []
}


const getEditAttrOptions = (id: number) => {
  const attrValueList = compProductParam.value.productAttributeValueList
  return attrValueList?.find(item => item.productAttributeId === id)?.value?.split(',')
}


const getEditAttrValues = (index: number) => {
  const skuList = compProductParam.value.skuStockList!
  const values = new Set<string>()
  for (let i = 0; i < skuList.length; i++) {
    const sku = skuList[i]
    const value = parseSkuSpData(sku?.spData)[index]?.value
    if (value !== undefined) values.add(value)
  }
  return Array.from(values)
}


const getEditParamValue = (id: number) => {
  return compProductParam.value.productAttributeValueList?.find(item => item.productAttributeId === id)?.value
}

const handleProductAttrChange = async (value: number) => {
  const requestId = ++productAttrRequestId
  try {
    const [attributes, parameters] = await Promise.all([
      fetchProductAttrList(0, value),
      fetchProductAttrList(1, value)
    ])
    if (requestId !== productAttrRequestId) return
    state.selectProductAttr = buildSelectProductAttr(attributes)
    state.selectProductParam = buildSelectProductParam(parameters)
    if (isEdit) refreshProductAttrPics()
  } catch (error: unknown) {
    if (requestId !== productAttrRequestId) return
    console.error('Failed to load product attributes:', error)
    ElMessage.error(t('message.operationFailed'))
  }
}

const getInputListArr = (inputList: string) => {
  return inputList.split(',')
}

const showAttrWarning = (message: string) => {
  ElMessage({ message, type: 'warning', duration: 1000 })
}

const handleAddProductAttrValue = (idx: number) => {
  const options = state.selectProductAttr[idx]!.options
  if (state.addProductAttrValue == null || state.addProductAttrValue == '') {
    showAttrWarning(t('pms.productAttr.valueRequired'))
    return
  }
  if (options!.indexOf(state.addProductAttrValue) !== -1) {
    showAttrWarning(t('pms.productAttr.valueDuplicate'))
    return
  }
  options?.push(state.addProductAttrValue)
  state.addProductAttrValue = ''
}

const handleRemoveProductAttrValue = (idx: number, index: number) => {
  state.selectProductAttr[idx]?.options?.splice(index, 1)
}

const getProductSkuSp = (row: PmsSkuStock, index: number) => {
  return parseSkuSpData(row.spData)[index]?.value ?? null
}

const handleRefreshProductSkuList = async () => {
  try {
    await ElMessageBox.confirm(t('product.confirmRefreshSku'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    refreshProductAttrPics()
    refreshProductSkuList()
  } catch (error: unknown) {
    handleConfirmationError(error, 'refresh product SKU list')
  }
}

const syncSkuPrice = () => {
  const skuStockList = compProductParam.value.skuStockList
  const price = skuStockList?.[0]?.price
  if (!skuStockList?.length || price == null) return
  compProductParam.value.skuStockList = skuStockList.map(item => ({ ...item, price }))
}

const syncSkuStock = () => {
  const skuStockList = compProductParam.value.skuStockList
  const firstSku = skuStockList?.[0]
  if (!firstSku || !skuStockList?.length) return
  compProductParam.value.skuStockList = skuStockList.map(item => ({
    ...item,
    stock: firstSku.stock,
    lowStock: firstSku.lowStock
  }))
}

const handleSyncProductSkuPrice = async () => {
  try {
    await ElMessageBox.confirm(t('product.confirmSyncPrice'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    syncSkuPrice()
  } catch (error: unknown) {
    handleConfirmationError(error, 'sync product SKU prices')
  }
}

const handleSyncProductSkuStock = async () => {
  try {
    await ElMessageBox.confirm(t('product.confirmSyncStock'), t('dialog.title'), {
      confirmButtonText: t('common.confirm'),
      cancelButtonText: t('common.cancel'),
      type: 'warning'
    })
    syncSkuStock()
  } catch (error: unknown) {
    handleConfirmationError(error, 'sync product SKU stock')
  }
}

const makeSkuPair = (attr: ProductAttrVo, index: number): SkuSpPair => ({
  key: attr.name,
  value: attr.values?.[index]
})

const refreshProductSkuList = () => {
  const combinations = state.selectProductAttr.reduce<SkuSpPair[][]>((current, attr) => {
    const values = attr.values ?? []
    if (values.length === 0) return current
    return current.flatMap(pairs => values.map((_, index) => [...pairs, makeSkuPair(attr, index)]))
  }, [[]])
  compProductParam.value.skuStockList = combinations
    .filter(pairs => pairs.length > 0)
    .map(pairs => ({ spData: JSON.stringify(pairs) }))
}

const refreshProductAttrPics = () => {
  state.selectProductAttrPics = []
  if (state.selectProductAttr && state.selectProductAttr.length >= 1) {
    const values = state.selectProductAttr[0]!.values!
    for (let i = 0; i < values.length; i++) {
      let pic = undefined
      if (isEdit) {
        
        pic = getProductSkuPic(values[i]!)
      }
      state.selectProductAttrPics.push({ name: values[i], pic: pic })
    }
  }
}


const getProductSkuPic = (name: string) => {
  return compProductParam.value.skuStockList?.find(item => {
    return name === parseSkuSpData(item.spData)[0]?.value
  })?.pic
}


const mergeProductAttrValue = () => {
  compProductParam.value.productAttributeValueList = []
  for (let i = 0; i < state.selectProductAttr.length; i++) {
    const attr = state.selectProductAttr[i]!
    if (attr.handAddStatus === 1 && attr.options != null && attr.options.length > 0) {
      compProductParam.value.productAttributeValueList.push({
        productAttributeId: attr.id,
        value: getOptionStr(attr.options)
      })
    }
  }
  for (let i = 0; i < state.selectProductParam.length; i++) {
    const param = state.selectProductParam[i]!
    compProductParam.value.productAttributeValueList.push({
      productAttributeId: param.id,
      value: param.value
    })
  }
}


const mergeProductAttrPics = () => {
  for (let i = 0; i < state.selectProductAttrPics.length; i++) {
    const skuStockList = compProductParam.value.skuStockList!
    for (let j = 0; j < skuStockList.length; j++) {
      const firstValue = parseSkuSpData(skuStockList[j]?.spData)[0]?.value
      if (firstValue === state.selectProductAttrPics[i]!.name) {
        skuStockList[j]!.pic = state.selectProductAttrPics[i]!.pic
      }
    }
  }
}

const getOptionStr = (arr: string[]) => {
  let str = ''
  for (let i = 0; i < arr.length; i++) {
    str += arr[i]
    if (i != arr.length - 1) {
      str += ','
    }
  }
  return str
}

const handleRemoveProductSku = (index: number) => {
  const list = compProductParam.value.skuStockList!
  if (list.length === 1) {
    list.pop()
  } else {
    list.splice(index, 1)
  }
}

const getParamInputList = (inputList: string) => {
  return inputList.split(',')
}

const handlePrev = () => {
  emit('prev-step')
}

const handleNext = () => {
  mergeProductAttrValue()
  mergeProductAttrPics()
  emit('next-step')
}

  return {
    t,
    state,
    productId,
    getProductAttrCateList,
    hasAttrPic,
    selectProductPics,
    handleEditCreated,
    buildSelectProductAttr,
    buildSelectProductParam,
    getEditAttrOptions,
    getEditAttrValues,
    getEditParamValue,
    handleProductAttrChange,
    getInputListArr,
    showAttrWarning,
    handleAddProductAttrValue,
    handleRemoveProductAttrValue,
    getProductSkuSp,
    handleRefreshProductSkuList,
    syncSkuPrice,
    syncSkuStock,
    handleSyncProductSkuPrice,
    handleSyncProductSkuStock,
    makeSkuPair,
    refreshProductSkuList,
    refreshProductAttrPics,
    getProductSkuPic,
    mergeProductAttrValue,
    mergeProductAttrPics,
    getOptionStr,
    handleRemoveProductSku,
    getParamInputList,
    handlePrev,
    handleNext
  }
}
