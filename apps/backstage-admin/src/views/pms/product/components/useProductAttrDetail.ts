import { reactive, computed, onBeforeUnmount, onMounted, type Ref, watch } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import { getProductAttributeCategoryListAPI as fetchProductAttrCateList } from '@/apis/productAttrCate'
import { getProductAttributeListAPI } from '@/apis/productAttr'
import type { PmsProductParam } from '@/types/product'
import type { ElSelectDataVo } from '@/types/common'
import type { PmsProductAttribute, ProductAttrPicVo, ProductAttrVo, ProductParamVo } from '@/types/productAttr'
import type { PmsSkuStock } from '@/types/skuStock'
import { useI18n } from 'vue-i18n'

type SkuSpPair = { key: string; value: string | undefined }
type Translate = (key: string) => string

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

class ProductAttrDetailController {
  private productAttrRequestId = 0

  state = reactive({
    hasEditCreated: false,
    productAttributeCategoryOptions: [] as ElSelectDataVo[],
    selectProductAttr: [] as ProductAttrVo[],
    selectProductParam: [] as ProductParamVo[],
    selectProductAttrPics: [] as ProductAttrPicVo[],
    addProductAttrValue: '',
    activeHtmlName: 'pc'
  })
  productId = computed(() => this.compProductParam.value.id)
  hasAttrPic = computed(() => this.state.selectProductAttrPics.length >= 1)
  selectProductPics = computed({
    get: () => {
      const pics: string[] = []
      if (!this.compProductParam.value.pic || this.compProductParam.value.pic === '') return pics
      pics.push(this.compProductParam.value.pic)
      if (!this.compProductParam.value.albumPics || this.compProductParam.value.albumPics === '') return pics
      const albumPics = this.compProductParam.value.albumPics.split(',')
      pics.push(...albumPics)
      return pics
    },
    set: (newValue) => {
      if (!newValue || newValue.length === 0) {
        this.compProductParam.value.pic = undefined
        this.compProductParam.value.albumPics = undefined
        return
      }
      this.compProductParam.value.pic = newValue[0]
      this.compProductParam.value.albumPics = ''
      for (let i = 1; i < newValue.length; i++) {
        this.compProductParam.value.albumPics += newValue[i]
        if (i !== newValue.length - 1) this.compProductParam.value.albumPics += ','
      }
    }
  })

  constructor(
    private isEdit: boolean,
    private emit: (event: 'prev-step' | 'next-step') => void,
    private compProductParam: Ref<PmsProductParam>,
    private t: Translate
  ) {
    watch(this.productId, () => {
      if (this.isEdit) this.handleEditCreated()
    })
    onMounted(() => { void this.getProductAttrCateList() })
    onBeforeUnmount(() => { this.productAttrRequestId += 1 })
  }

  handleConfirmationError(error: unknown, action: string) {
    if (error === 'cancel' || error === 'close') return
    console.error(`Failed to ${action}:`, error)
    ElMessage.error(this.t('message.operationFailed'))
  }

  async getProductAttrCateList() {
    try {
      const res = await fetchProductAttrCateList({ pageNum: 1, pageSize: 100 })
      this.state.productAttributeCategoryOptions = (res.data.list ?? []).map(item => ({
        label: item.name,
        value: item.id!
      }))
    } catch (error: unknown) {
      console.error('Failed to load product attribute categories:', error)
      ElMessage.error(this.t('message.operationFailed'))
    }
  }

  handleEditCreated() {
    if (this.compProductParam.value.productAttributeCategoryId) {
      this.handleProductAttrChange(this.compProductParam.value.productAttributeCategoryId)
    }
    this.state.hasEditCreated = true
  }

  buildSelectProductAttr(list: PmsProductAttribute[]): ProductAttrVo[] {
    return list.map((item, i) => {
      let options: string[] | undefined = []
      let values: string[] = []
      if (this.isEdit) {
        if (item.handAddStatus === 1) options = this.getEditAttrOptions(item.id!)
        values = this.getEditAttrValues(i)
      }
      return { id: item.id, name: item.name, handAddStatus: item.handAddStatus, inputList: item.inputList, values, options }
    })
  }

  buildSelectProductParam(list: PmsProductAttribute[]): ProductParamVo[] {
    return list.map(item => ({
      id: item.id,
      name: item.name,
      value: this.isEdit ? this.getEditParamValue(item.id!) : undefined,
      inputType: item.inputType,
      inputList: item.inputList
    }))
  }

  async fetchProductAttrList(type: number, categoryId: number) {
    const res = await getProductAttributeListAPI(categoryId, { pageNum: 1, pageSize: 100, type })
    return res.data.list ?? []
  }

  getEditAttrOptions(id: number) {
    const attrValueList = this.compProductParam.value.productAttributeValueList
    return attrValueList?.find(item => item.productAttributeId === id)?.value?.split(',')
  }

  getEditAttrValues(index: number) {
    const skuList = this.compProductParam.value.skuStockList ?? []
    const values = new Set<string>()
    for (let i = 0; i < skuList.length; i++) {
      const value = parseSkuSpData(skuList[i]?.spData)[index]?.value
      if (value !== undefined) values.add(value)
    }
    return Array.from(values)
  }

  getEditParamValue(id: number) {
    return this.compProductParam.value.productAttributeValueList?.find(item => item.productAttributeId === id)?.value
  }

  async handleProductAttrChange(value: number) {
    const requestId = ++this.productAttrRequestId
    try {
      const [attributes, parameters] = await Promise.all([
        this.fetchProductAttrList(0, value),
        this.fetchProductAttrList(1, value)
      ])
      if (requestId !== this.productAttrRequestId) return
      this.state.selectProductAttr = this.buildSelectProductAttr(attributes)
      this.state.selectProductParam = this.buildSelectProductParam(parameters)
      if (this.isEdit) this.refreshProductAttrPics()
    } catch (error: unknown) {
      if (requestId !== this.productAttrRequestId) return
      console.error('Failed to load product attributes:', error)
      ElMessage.error(this.t('message.operationFailed'))
    }
  }

  getInputListArr(inputList: string) {
    return inputList.split(',')
  }

  showAttrWarning(message: string) {
    ElMessage({ message, type: 'warning', duration: 1000 })
  }

  handleAddProductAttrValue(idx: number) {
    const options = this.state.selectProductAttr[idx]!.options
    if (this.state.addProductAttrValue == null || this.state.addProductAttrValue == '') {
      this.showAttrWarning(this.t('pms.productAttr.valueRequired'))
      return
    }
    if (options!.indexOf(this.state.addProductAttrValue) !== -1) {
      this.showAttrWarning(this.t('pms.productAttr.valueDuplicate'))
      return
    }
    options?.push(this.state.addProductAttrValue)
    this.state.addProductAttrValue = ''
  }

  handleRemoveProductAttrValue(idx: number, index: number) {
    this.state.selectProductAttr[idx]?.options?.splice(index, 1)
  }

  getProductSkuSp(row: PmsSkuStock, index: number) {
    return parseSkuSpData(row.spData)[index]?.value ?? null
  }

  async handleRefreshProductSkuList() {
    try {
      await ElMessageBox.confirm(this.t('product.confirmRefreshSku'), this.t('dialog.title'), {
        confirmButtonText: this.t('common.confirm'),
        cancelButtonText: this.t('common.cancel'),
        type: 'warning'
      })
      this.refreshProductAttrPics()
      this.refreshProductSkuList()
    } catch (error: unknown) {
      this.handleConfirmationError(error, 'refresh product SKU list')
    }
  }

  syncSkuPrice() {
    const skuStockList = this.compProductParam.value.skuStockList
    const price = skuStockList?.[0]?.price
    if (!skuStockList?.length || price == null) return
    this.compProductParam.value.skuStockList = skuStockList.map(item => ({ ...item, price }))
  }

  syncSkuStock() {
    const skuStockList = this.compProductParam.value.skuStockList
    const firstSku = skuStockList?.[0]
    if (!firstSku || !skuStockList?.length) return
    this.compProductParam.value.skuStockList = skuStockList.map(item => ({
      ...item,
      stock: firstSku.stock,
      lowStock: firstSku.lowStock
    }))
  }

  async handleSyncProductSkuPrice() {
    try {
      await ElMessageBox.confirm(this.t('product.confirmSyncPrice'), this.t('dialog.title'), {
        confirmButtonText: this.t('common.confirm'),
        cancelButtonText: this.t('common.cancel'),
        type: 'warning'
      })
      this.syncSkuPrice()
    } catch (error: unknown) {
      this.handleConfirmationError(error, 'sync product SKU prices')
    }
  }

  async handleSyncProductSkuStock() {
    try {
      await ElMessageBox.confirm(this.t('product.confirmSyncStock'), this.t('dialog.title'), {
        confirmButtonText: this.t('common.confirm'),
        cancelButtonText: this.t('common.cancel'),
        type: 'warning'
      })
      this.syncSkuStock()
    } catch (error: unknown) {
      this.handleConfirmationError(error, 'sync product SKU stock')
    }
  }

  makeSkuPair(attr: ProductAttrVo, index: number): SkuSpPair {
    return { key: attr.name, value: attr.values?.[index] }
  }

  refreshProductSkuList() {
    const combinations = this.state.selectProductAttr.reduce<SkuSpPair[][]>((current, attr) => {
      const values = attr.values ?? []
      if (values.length === 0) return current
      return current.flatMap(pairs => values.map((_, index) => [...pairs, this.makeSkuPair(attr, index)]))
    }, [[]])
    this.compProductParam.value.skuStockList = combinations
      .filter(pairs => pairs.length > 0)
      .map(pairs => ({ spData: JSON.stringify(pairs) }))
  }

  refreshProductAttrPics() {
    this.state.selectProductAttrPics = []
    if (this.state.selectProductAttr && this.state.selectProductAttr.length >= 1) {
      const values = this.state.selectProductAttr[0]!.values!
      for (let i = 0; i < values.length; i++) {
        const pic = this.isEdit ? this.getProductSkuPic(values[i]!) : undefined
        this.state.selectProductAttrPics.push({ name: values[i], pic: pic })
      }
    }
  }

  getProductSkuPic(name: string) {
    return this.compProductParam.value.skuStockList?.find(item => {
      return name === parseSkuSpData(item.spData)[0]?.value
    })?.pic
  }

  mergeProductAttrValue() {
    this.compProductParam.value.productAttributeValueList = []
    for (let i = 0; i < this.state.selectProductAttr.length; i++) {
      const attr = this.state.selectProductAttr[i]!
      if (attr.handAddStatus === 1 && attr.options != null && attr.options.length > 0) {
        this.compProductParam.value.productAttributeValueList.push({
          productAttributeId: attr.id,
          value: this.getOptionStr(attr.options)
        })
      }
    }
    for (let i = 0; i < this.state.selectProductParam.length; i++) {
      const param = this.state.selectProductParam[i]!
      this.compProductParam.value.productAttributeValueList.push({
        productAttributeId: param.id,
        value: param.value
      })
    }
  }

  mergeProductAttrPics() {
    for (let i = 0; i < this.state.selectProductAttrPics.length; i++) {
      const skuStockList = this.compProductParam.value.skuStockList ?? []
      for (let j = 0; j < skuStockList.length; j++) {
        const firstValue = parseSkuSpData(skuStockList[j]?.spData)[0]?.value
        if (firstValue === this.state.selectProductAttrPics[i]!.name) {
          skuStockList[j]!.pic = this.state.selectProductAttrPics[i]!.pic
        }
      }
    }
  }

  getOptionStr(arr: string[]) {
    let str = ''
    for (let i = 0; i < arr.length; i++) {
      str += arr[i]
      if (i != arr.length - 1) str += ','
    }
    return str
  }

  handleRemoveProductSku(index: number) {
    const list = this.compProductParam.value.skuStockList!
    if (list.length === 1) list.pop()
    else list.splice(index, 1)
  }

  getParamInputList(inputList: string) {
    return inputList.split(',')
  }

  handlePrev() {
    this.emit('prev-step')
  }

  handleNext() {
    this.mergeProductAttrValue()
    this.mergeProductAttrPics()
    this.emit('next-step')
  }

  exposeState() {
    return {
      t: this.t,
      state: this.state,
      hasAttrPic: this.hasAttrPic,
      selectProductPics: this.selectProductPics,
    }
  }

  exposeActions() {
    return {
      handleProductAttrChange: (value: number) => this.handleProductAttrChange(value),
      getInputListArr: (inputList: string) => this.getInputListArr(inputList),
      handleAddProductAttrValue: (idx: number) => this.handleAddProductAttrValue(idx),
      handleRemoveProductAttrValue: (idx: number, index: number) => this.handleRemoveProductAttrValue(idx, index),
      getProductSkuSp: (row: PmsSkuStock, index: number) => this.getProductSkuSp(row, index),
      handleRefreshProductSkuList: () => this.handleRefreshProductSkuList(),
      handleSyncProductSkuPrice: () => this.handleSyncProductSkuPrice(),
      handleSyncProductSkuStock: () => this.handleSyncProductSkuStock(),
      handleRemoveProductSku: (index: number) => this.handleRemoveProductSku(index),
      getParamInputList: (inputList: string) => this.getParamInputList(inputList),
      handlePrev: () => this.handlePrev(),
      handleNext: () => this.handleNext(),
    }
  }
}

export const useProductAttrDetail = (
  isEdit: boolean,
  emit: (event: 'prev-step' | 'next-step') => void,
  compProductParam: Ref<PmsProductParam>
) => {
  const { t } = useI18n()
  const controller = new ProductAttrDetailController(isEdit, emit, compProductParam, key => t(key))
  return { ...controller.exposeState(), ...controller.exposeActions() }
}
