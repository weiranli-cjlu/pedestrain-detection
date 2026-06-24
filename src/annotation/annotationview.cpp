#include "annotationview.h"

#include <QFileInfo>
#include <QDir>
#include <QGraphicsPixmapItem>
#include <QGraphicsSimpleTextItem>
#include <QGraphicsSceneHoverEvent>
#include <QGraphicsSceneMouseEvent>
#include <QKeyEvent>
#include <QMouseEvent>
#include <QPainter>
#include <QPen>
#include <QScrollBar>
#include <QWheelEvent>
#include <QKeySequence>

#include <algorithm>
#include <functional>

namespace {
constexpr int ClassRole = Qt::UserRole + 1;
constexpr qreal HandleSize = 8.0;
constexpr int MaxUndoSteps = 100;

bool sameRect(const QRectF &left, const QRectF &right)
{
    constexpr qreal epsilon = 0.000001;
    return qAbs(left.x() - right.x()) < epsilon
        && qAbs(left.y() - right.y()) < epsilon
        && qAbs(left.width() - right.width()) < epsilon
        && qAbs(left.height() - right.height()) < epsilon;
}

bool sameAnnotations(const QVector<YoloAnnotation> &left, const QVector<YoloAnnotation> &right)
{
    if (left.size() != right.size()) return false;
    for (qsizetype i = 0; i < left.size(); ++i) {
        if (left[i].classId != right[i].classId
            || !sameRect(left[i].normalizedRect, right[i].normalizedRect))
            return false;
    }
    return true;
}

QRectF itemSceneRect(const QGraphicsRectItem *item)
{
    return item->mapRectToScene(item->rect());
}

class ClassLabelItem final : public QGraphicsSimpleTextItem
{
public:
    explicit ClassLabelItem(QGraphicsItem *parent = nullptr) : QGraphicsSimpleTextItem(parent)
    {
        setBrush(Qt::white);
        setFlag(ItemIgnoresTransformations);
        setAcceptedMouseButtons(Qt::NoButton);
    }

    QRectF boundingRect() const override
    {
        return QGraphicsSimpleTextItem::boundingRect().adjusted(-4, -2, 4, 2);
    }

    void paint(QPainter *painter, const QStyleOptionGraphicsItem *option,
               QWidget *widget = nullptr) override
    {
        painter->save();
        painter->setPen(Qt::NoPen);
        painter->setBrush(QColor(20, 24, 31, 210));
        painter->drawRoundedRect(boundingRect(), 3, 3);
        painter->translate(4, 2);
        QGraphicsSimpleTextItem::paint(painter, option, widget);
        painter->restore();
    }
};

class ResizeRectItem final : public QGraphicsRectItem
{
public:
    explicit ResizeRectItem(const QRectF &sceneRect, const QRectF &bounds,
                            std::function<void()> editFinished)
        : QGraphicsRectItem(0, 0, sceneRect.width(), sceneRect.height()), m_bounds(bounds),
          m_editFinished(std::move(editFinished))
    {
        setPos(sceneRect.topLeft());
        setAcceptHoverEvents(true);
        setFlags(ItemIsSelectable | ItemIsMovable | ItemIsFocusable | ItemSendsGeometryChanges);
        m_label = new ClassLabelItem(this);
        m_label->setPos(4, 4);
    }

    void setClassLabel(int classId, const QString &text)
    {
        setData(ClassRole, classId);
        m_label->setText(text);
        setToolTip(QString("%1 · 拖动移动 · Delete 删除").arg(text));
    }

protected:
    void hoverMoveEvent(QGraphicsSceneHoverEvent *event) override
    {
        m_edges = edgesAt(event->pos());
        if ((m_edges & Qt::LeftEdge && m_edges & Qt::TopEdge)
            || (m_edges & Qt::RightEdge && m_edges & Qt::BottomEdge))
            setCursor(Qt::SizeFDiagCursor);
        else if ((m_edges & Qt::RightEdge && m_edges & Qt::TopEdge)
                 || (m_edges & Qt::LeftEdge && m_edges & Qt::BottomEdge))
            setCursor(Qt::SizeBDiagCursor);
        else if (m_edges & (Qt::LeftEdge | Qt::RightEdge))
            setCursor(Qt::SizeHorCursor);
        else if (m_edges & (Qt::TopEdge | Qt::BottomEdge))
            setCursor(Qt::SizeVerCursor);
        else
            setCursor(Qt::SizeAllCursor);
        QGraphicsRectItem::hoverMoveEvent(event);
    }

    void mousePressEvent(QGraphicsSceneMouseEvent *event) override
    {
        m_edges = edgesAt(event->pos());
        m_resizing = m_edges != Qt::Edges();
        m_pressScene = event->scenePos();
        m_originalSceneRect = itemSceneRect(this);
        QGraphicsRectItem::mousePressEvent(event);
    }

    void mouseMoveEvent(QGraphicsSceneMouseEvent *event) override
    {
        if (!m_resizing) {
            QGraphicsRectItem::mouseMoveEvent(event);
            return;
        }
        QRectF candidate = m_originalSceneRect;
        const QPointF delta = event->scenePos() - m_pressScene;
        if (m_edges & Qt::LeftEdge) candidate.setLeft(candidate.left() + delta.x());
        if (m_edges & Qt::RightEdge) candidate.setRight(candidate.right() + delta.x());
        if (m_edges & Qt::TopEdge) candidate.setTop(candidate.top() + delta.y());
        if (m_edges & Qt::BottomEdge) candidate.setBottom(candidate.bottom() + delta.y());
        candidate = candidate.normalized().intersected(m_bounds);
        if (candidate.width() < 4 || candidate.height() < 4) return;
        prepareGeometryChange();
        setPos(candidate.topLeft());
        setRect(0, 0, candidate.width(), candidate.height());
    }

    void mouseReleaseEvent(QGraphicsSceneMouseEvent *event) override
    {
        m_resizing = false;
        QGraphicsRectItem::mouseReleaseEvent(event);
        if (!sameRect(m_originalSceneRect, itemSceneRect(this)) && m_editFinished)
            m_editFinished();
    }

    QVariant itemChange(GraphicsItemChange change, const QVariant &value) override
    {
        if (change == ItemPositionChange && scene()) {
            QPointF position = value.toPointF();
            const QRectF local = rect();
            position.setX(qBound(m_bounds.left(), position.x(), m_bounds.right() - local.width()));
            position.setY(qBound(m_bounds.top(), position.y(), m_bounds.bottom() - local.height()));
            return position;
        }
        return QGraphicsRectItem::itemChange(change, value);
    }

private:
    Qt::Edges edgesAt(const QPointF &point) const
    {
        Qt::Edges edges;
        if (qAbs(point.x() - rect().left()) <= HandleSize) edges |= Qt::LeftEdge;
        if (qAbs(point.x() - rect().right()) <= HandleSize) edges |= Qt::RightEdge;
        if (qAbs(point.y() - rect().top()) <= HandleSize) edges |= Qt::TopEdge;
        if (qAbs(point.y() - rect().bottom()) <= HandleSize) edges |= Qt::BottomEdge;
        return edges;
    }

    QRectF m_bounds;
    Qt::Edges m_edges;
    bool m_resizing = false;
    QPointF m_pressScene;
    QRectF m_originalSceneRect;
    ClassLabelItem *m_label = nullptr;
    std::function<void()> m_editFinished;
};

QString classLabel(int classId, const QStringList &classNames)
{
    const QString name = classId >= 0 && classId < classNames.size()
        && !classNames[classId].isEmpty()
        ? classNames[classId] : QString("class_%1").arg(classId);
    return QString("%1 · %2").arg(classId).arg(name);
}
}

AnnotationView::AnnotationView(QWidget *parent) : QGraphicsView(parent), m_scene(new QGraphicsScene(this))
{
    setScene(m_scene);
    setRenderHints(QPainter::Antialiasing | QPainter::SmoothPixmapTransform);
    setDragMode(QGraphicsView::NoDrag);
    setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
    setBackgroundBrush(QColor("#171a21"));
    setFocusPolicy(Qt::StrongFocus);
}

bool AnnotationView::loadImage(const QString &path, QString *error)
{
    if (!m_imagePath.isEmpty() && !save(error)) return false;
    QPixmap pixmap(path);
    if (pixmap.isNull()) {
        if (error) *error = "无法读取图像：" + path;
        return false;
    }
    m_scene->clear();
    m_imageItem = m_scene->addPixmap(pixmap);
    m_imageItem->setZValue(-1);
    m_scene->setSceneRect(pixmap.rect());
    m_imagePath = path;

    QVector<YoloAnnotation> labels;
    if (!DatasetManager::readYolo(labelPath(), &labels, error)) return false;
    for (const auto &label : labels) {
        const QRectF b = imageBounds();
        addBox(QRectF(label.normalizedRect.x() * b.width(),
                      label.normalizedRect.y() * b.height(),
                      label.normalizedRect.width() * b.width(),
                      label.normalizedRect.height() * b.height()), label.classId);
    }
    resetHistory();
    fitImage();
    Q_EMIT statusMessage(QString("%1 · %2 个标注框").arg(QFileInfo(path).fileName()).arg(labels.size()));
    return true;
}

bool AnnotationView::save(QString *error)
{
    if (m_imagePath.isEmpty()) return true;
    const QRectF bounds = imageBounds();
    QVector<YoloAnnotation> labels;
    for (QGraphicsItem *item : m_scene->items()) {
        auto *rect = qgraphicsitem_cast<QGraphicsRectItem *>(item);
        if (!rect || rect == m_preview) continue;
        const QRectF r = itemSceneRect(rect).intersected(bounds);
        if (r.width() < 2 || r.height() < 2) continue;
        labels.append({rect->data(ClassRole).toInt(),
                       QRectF(r.x() / bounds.width(), r.y() / bounds.height(),
                              r.width() / bounds.width(), r.height() / bounds.height())});
    }
    return DatasetManager::writeYolo(labelPath(), labels, error);
}

void AnnotationView::addBox(const QRectF &rect, int classId)
{
    auto *item = new ResizeRectItem(
        rect.normalized().intersected(imageBounds()), imageBounds(),
        [this] {
            recordSnapshot();
            Q_EMIT annotationChanged();
        });
    m_scene->addItem(item);
    item->setPen(QPen(QColor("#40d9ff"), 2));
    item->setBrush(QColor(64, 217, 255, 35));
    item->setClassLabel(classId, classLabel(classId, m_classNames));
}

void AnnotationView::setClassNames(const QStringList &names)
{
    m_classNames = names;
    for (QGraphicsItem *item : m_scene->items()) {
        if (auto *rect = dynamic_cast<ResizeRectItem *>(item)) {
            const int classId = rect->data(ClassRole).toInt();
            rect->setClassLabel(classId, classLabel(classId, m_classNames));
        }
    }
}

void AnnotationView::setCurrentClass(int classId)
{
    m_currentClass = qMax(0, classId);
}

int AnnotationView::setSelectedClass(int classId)
{
    const int selectedClass = qMax(0, classId);
    int selected = 0;
    int changed = 0;
    for (QGraphicsItem *item : m_scene->selectedItems()) {
        if (auto *rect = dynamic_cast<ResizeRectItem *>(item)) {
            ++selected;
            if (rect->data(ClassRole).toInt() == selectedClass) continue;
            rect->setClassLabel(selectedClass, classLabel(selectedClass, m_classNames));
            ++changed;
        }
    }
    if (changed > 0) {
        recordSnapshot();
        Q_EMIT annotationChanged();
    }
    return selected;
}

void AnnotationView::deleteSelected()
{
    const auto selected = m_scene->selectedItems();
    int deleted = 0;
    for (QGraphicsItem *item : selected) {
        if (dynamic_cast<ResizeRectItem *>(item)) {
            delete item;
            ++deleted;
        }
    }
    if (deleted > 0) {
        recordSnapshot();
        Q_EMIT annotationChanged();
    }
}

void AnnotationView::undo()
{
    if (!canUndo()) return;
    const bool oldCanUndo = canUndo();
    const bool oldCanRedo = canRedo();
    --m_historyIndex;
    restoreSnapshot(m_history[m_historyIndex]);
    emitHistoryAvailability(oldCanUndo, oldCanRedo);
    Q_EMIT annotationChanged();
}

void AnnotationView::redo()
{
    if (!canRedo()) return;
    const bool oldCanUndo = canUndo();
    const bool oldCanRedo = canRedo();
    ++m_historyIndex;
    restoreSnapshot(m_history[m_historyIndex]);
    emitHistoryAvailability(oldCanUndo, oldCanRedo);
    Q_EMIT annotationChanged();
}

bool AnnotationView::canUndo() const { return m_historyIndex > 0; }
bool AnnotationView::canRedo() const
{
    return m_historyIndex >= 0 && m_historyIndex + 1 < m_history.size();
}

void AnnotationView::fitImage()
{
    if (m_imageItem) fitInView(m_imageItem, Qt::KeepAspectRatio);
}

void AnnotationView::rotateImage(qreal degrees) { rotate(degrees); }
QString AnnotationView::imagePath() const { return m_imagePath; }
int AnnotationView::boxCount() const
{
    int result = 0;
    for (QGraphicsItem *item : m_scene->items())
        if (qgraphicsitem_cast<QGraphicsRectItem *>(item) && item != m_preview) ++result;
    return result;
}

QVector<YoloAnnotation> AnnotationView::annotations() const
{
    QVector<YoloAnnotation> result;
    const QRectF bounds = imageBounds();
    if (bounds.isEmpty()) return result;
    for (QGraphicsItem *item : m_scene->items()) {
        auto *rect = qgraphicsitem_cast<QGraphicsRectItem *>(item);
        if (!rect || rect == m_preview) continue;
        const QRectF r = itemSceneRect(rect).intersected(bounds);
        if (r.width() < 2 || r.height() < 2) continue;
        result.append({rect->data(ClassRole).toInt(),
                       QRectF(r.x() / bounds.width(), r.y() / bounds.height(),
                              r.width() / bounds.width(), r.height() / bounds.height())});
    }
    std::sort(result.begin(), result.end(), [](const YoloAnnotation &left,
                                                const YoloAnnotation &right) {
        if (left.classId != right.classId) return left.classId < right.classId;
        if (left.normalizedRect.x() != right.normalizedRect.x())
            return left.normalizedRect.x() < right.normalizedRect.x();
        if (left.normalizedRect.y() != right.normalizedRect.y())
            return left.normalizedRect.y() < right.normalizedRect.y();
        if (left.normalizedRect.width() != right.normalizedRect.width())
            return left.normalizedRect.width() < right.normalizedRect.width();
        return left.normalizedRect.height() < right.normalizedRect.height();
    });
    return result;
}

void AnnotationView::recordSnapshot()
{
    if (m_restoringHistory || m_imagePath.isEmpty()) return;
    const QVector<YoloAnnotation> snapshot = annotations();
    if (m_historyIndex >= 0 && sameAnnotations(m_history[m_historyIndex], snapshot)) return;

    const bool oldCanUndo = canUndo();
    const bool oldCanRedo = canRedo();
    if (m_historyIndex + 1 < m_history.size())
        m_history.resize(m_historyIndex + 1);
    m_history.append(snapshot);
    if (m_history.size() > MaxUndoSteps + 1)
        m_history.removeFirst();
    m_historyIndex = m_history.size() - 1;
    emitHistoryAvailability(oldCanUndo, oldCanRedo);
}

void AnnotationView::resetHistory()
{
    const bool oldCanUndo = canUndo();
    const bool oldCanRedo = canRedo();
    m_history = {annotations()};
    m_historyIndex = 0;
    emitHistoryAvailability(oldCanUndo, oldCanRedo);
}

void AnnotationView::restoreSnapshot(const QVector<YoloAnnotation> &snapshot)
{
    m_restoringHistory = true;
    const auto items = m_scene->items();
    for (QGraphicsItem *item : items)
        if (dynamic_cast<ResizeRectItem *>(item)) delete item;

    const QRectF bounds = imageBounds();
    for (const YoloAnnotation &annotation : snapshot) {
        const QRectF &rect = annotation.normalizedRect;
        addBox(QRectF(rect.x() * bounds.width(), rect.y() * bounds.height(),
                      rect.width() * bounds.width(), rect.height() * bounds.height()),
               annotation.classId);
    }
    m_restoringHistory = false;
}

void AnnotationView::emitHistoryAvailability(bool oldCanUndo, bool oldCanRedo)
{
    if (oldCanUndo != canUndo()) Q_EMIT canUndoChanged(canUndo());
    if (oldCanRedo != canRedo()) Q_EMIT canRedoChanged(canRedo());
}

QString AnnotationView::labelPath() const
{
    const QFileInfo image(m_imagePath);
    return image.dir().filePath(image.completeBaseName() + ".txt");
}
QRectF AnnotationView::imageBounds() const { return m_imageItem ? m_imageItem->sceneBoundingRect() : QRectF(); }

void AnnotationView::wheelEvent(QWheelEvent *event)
{
    const qreal factor = event->angleDelta().y() > 0 ? 1.15 : 1.0 / 1.15;
    scale(factor, factor);
}

void AnnotationView::mousePressEvent(QMouseEvent *event)
{
    if (event->button() == Qt::MiddleButton) {
        m_panning = true; m_lastPan = event->pos(); setCursor(Qt::ClosedHandCursor); return;
    }
    if (event->button() == Qt::LeftButton && m_imageItem) {
        const QPointF scenePos = mapToScene(event->pos());
        if (imageBounds().contains(scenePos) && itemAt(event->pos()) == m_imageItem) {
            m_drawing = true;
            m_startScene = scenePos;
            m_preview = m_scene->addRect(QRectF(scenePos, scenePos), QPen(QColor("#ffcb4c"), 2, Qt::DashLine));
            return;
        }
    }
    QGraphicsView::mousePressEvent(event);
}

void AnnotationView::mouseMoveEvent(QMouseEvent *event)
{
    if (m_panning) {
        const QPoint delta = event->pos() - m_lastPan;
        m_lastPan = event->pos();
        horizontalScrollBar()->setValue(horizontalScrollBar()->value() - delta.x());
        verticalScrollBar()->setValue(verticalScrollBar()->value() - delta.y());
        return;
    }
    if (m_drawing && m_preview) {
        const QPointF point = mapToScene(event->pos());
        m_preview->setRect(QRectF(m_startScene, point).normalized().intersected(imageBounds()));
        return;
    }
    QGraphicsView::mouseMoveEvent(event);
}

void AnnotationView::mouseReleaseEvent(QMouseEvent *event)
{
    if (event->button() == Qt::MiddleButton) {
        m_panning = false; unsetCursor(); return;
    }
    if (m_drawing && event->button() == Qt::LeftButton) {
        const QRectF rect = m_preview->rect();
        delete m_preview; m_preview = nullptr; m_drawing = false;
        if (rect.width() >= 4 && rect.height() >= 4) {
            addBox(rect, m_currentClass);
            recordSnapshot();
            Q_EMIT annotationChanged();
        }
        return;
    }
    QGraphicsView::mouseReleaseEvent(event);
}

void AnnotationView::keyPressEvent(QKeyEvent *event)
{
    if (event->matches(QKeySequence::Undo)) { undo(); return; }
    if (event->matches(QKeySequence::Redo)
        || (event->key() == Qt::Key_Z
            && event->modifiers() == (Qt::ControlModifier | Qt::ShiftModifier))) {
        redo();
        return;
    }
    if (event->key() == Qt::Key_Delete) { deleteSelected(); return; }
    QGraphicsView::keyPressEvent(event);
}
