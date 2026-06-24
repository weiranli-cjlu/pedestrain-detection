#pragma once

#include "../dataset/datasetmanager.h"

#include <QGraphicsView>

class QGraphicsPixmapItem;
class QGraphicsRectItem;

class AnnotationView : public QGraphicsView
{
    Q_OBJECT
public:
    explicit AnnotationView(QWidget *parent = nullptr);

    bool loadImage(const QString &path, QString *error = nullptr);
    bool save(QString *error = nullptr);
    void setClassNames(const QStringList &names);
    void setCurrentClass(int classId);
    int setSelectedClass(int classId);
    void deleteSelected();
    void undo();
    void redo();
    bool canUndo() const;
    bool canRedo() const;
    void fitImage();
    void rotateImage(qreal degrees);
    QString imagePath() const;
    int boxCount() const;
    QVector<YoloAnnotation> annotations() const;

Q_SIGNALS:
    void annotationChanged();
    void statusMessage(const QString &message);
    void canUndoChanged(bool available);
    void canRedoChanged(bool available);

protected:
    void wheelEvent(QWheelEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void keyPressEvent(QKeyEvent *event) override;

private:
    void addBox(const QRectF &rect, int classId);
    void recordSnapshot();
    void resetHistory();
    void restoreSnapshot(const QVector<YoloAnnotation> &snapshot);
    void emitHistoryAvailability(bool oldCanUndo, bool oldCanRedo);
    QString labelPath() const;
    QRectF imageBounds() const;

    QGraphicsScene *m_scene = nullptr;
    QGraphicsPixmapItem *m_imageItem = nullptr;
    QString m_imagePath;
    QStringList m_classNames;
    int m_currentClass = 0;
    bool m_drawing = false;
    bool m_panning = false;
    QPointF m_startScene;
    QPoint m_lastPan;
    QGraphicsRectItem *m_preview = nullptr;
    QVector<QVector<YoloAnnotation>> m_history;
    int m_historyIndex = -1;
    bool m_restoringHistory = false;
};
